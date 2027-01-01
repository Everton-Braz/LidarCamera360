"""Lazy imports keep --help/--version fast and headless commands GUI-free."""
import argparse
import json
import time
import os
from pathlib import Path
import signal
import subprocess
import sys

# Ensure project root is on sys.path for direct CLI script execution
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from raven_app import __version__
from raven_app.branding import APP_NAME, APP_DESCRIPTION
from raven_app.config import DEFAULT_OPERATOR_RADIUS_M


def resources():
    return Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parents[1]))


def engine():
    packaged=resources()/'bin/fastlivo2.exe'
    return packaged if packaged.is_file() else resources()/'build/native/Release/fastlivo2.exe'


def positive(value):
    import math
    v=float(value)
    if not math.isfinite(v) or v<=0: raise argparse.ArgumentTypeError('must be finite and positive')
    return v


def finite(value):
    import math
    v=float(value)
    if not math.isfinite(v):raise argparse.ArgumentTypeError('must be finite')
    return v


def nonnegative(value):
    v = finite(value)
    if v < 0:
        raise argparse.ArgumentTypeError('must be non-negative')
    return v


def positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('must be a positive integer')
    if parsed <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return parsed


def unit_interval(value):
    v = finite(value)
    if not 0.0 < v < 1.0:
        raise argparse.ArgumentTypeError('must be greater than 0 and less than 1')
    return v


def ratio(value):
    v = finite(value)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError('must be between 0 and 1')
    return v


def optional_path(value):
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned or cleaned == '.':
        return None
    return Path(cleaned)


def add_mask_options(p):
    p.add_argument('--mask-persons', action='store_true',
                   help='Generate RF-DETR and configured fixed-area masks before colorization')
    p.add_argument('--mask-backend', choices=('vulkan', 'tensorrt'), default='vulkan',
                   help='RF-DETR inference backend (Vulkan needs no TensorRT; default: vulkan)')
    p.add_argument('--masks-dir', type=Path,
                   help='Reuse existing person masks from this directory')
    p.add_argument('--mask-model', type=Path,
                   help='Optional RF-DETR ONNX/engine model path (otherwise auto-discovered)')
    p.add_argument('--mask-threshold', type=unit_interval, default=0.35,
                   help='RF-DETR person confidence threshold (default: 0.35)')
    p.add_argument('--mask-margin', type=ratio, default=0.03,
                   help='Person mask expansion as a fraction of each detection box size (default: 0.03)')
    p.add_argument('--mask-config', type=Path,
                   help='JSON mask settings: fisheye border cutoff and per-camera rectangles')
    p.add_argument('--operator-radius', type=nonnegative, default=None,
                   help='Operator removal radius in meters; needs --mask-persons or --masks-dir '
                        f'(default: {DEFAULT_OPERATOR_RADIUS_M:g} with person masks, off without; 0 disables)')


def add_photometric_options(p):
    p.add_argument('--photometric', choices=('off', 'loglinear', 'ppisp-bilateral'), default='off',
                   help='Photometric correction mode (default: off)')
    p.add_argument('--photometric-params', type=Path,
                   help='Fitted photometric calibration JSON (used with a photometric correction mode)')


def add_rig_options(p):
    from raven_app.time_gating import DEFAULT_TIME_WINDOW_S
    p.add_argument('--profile', default=None,
                   help='Hardware rig profile id or JSON path: prior and plausibility reference '
                        'for per-capture calibrations (default: the profile marked is_default)')
    p.add_argument('--time-window', type=float, default=DEFAULT_TIME_WINDOW_S,
                   help='Colour each LiDAR point only from frames within ±seconds of its scan time, '
                        f'so cars/people that moved between passes do not ghost (default: {DEFAULT_TIME_WINDOW_S:g}; 0 disables)')
    p.add_argument('--remove-dynamic', action='store_true',
                   help='Delete moving objects from the SLAM cloud before colorization (ray carving: scans '
                        'that saw through a spot remove what was there) and, with person masks, people '
                        'standing still (removed where most unoccluded views mask them)')
    add_rig_refine_option(p)


def add_rig_refine_option(p, default='photometric'):
    p.add_argument('--rig-refine', choices=('photometric', 'dt', 'none'), default=default,
                   help='Per-capture refinement before direct colorization: photometric = time offset '
                        'and mount by multi-view colour consistency, accepted only if it improves '
                        'held-out frames and stays close to the profile; dt = time offset only; '
                        f'none = use the calibration as is (default: {default})')


def percentage_0_100(value):
    v = finite(value)
    if not 0.0 <= v <= 100.0:
        raise argparse.ArgumentTypeError('must be between 0 and 100')
    return v


def percentage_pos_100(value):
    v = finite(value)
    if not 0.0 < v <= 100.0:
        raise argparse.ArgumentTypeError('must be greater than 0 and at most 100')
    return v


def add_coverage_options(p, *, include_scope: bool = False):
    p.add_argument('--coverage-mode', choices=('off', 'auto', 'distinct', 'every_n', 'random', 'manual'),
                   default='off',
                   help='Post-SfM image coverage selection: auto (LiDAR + overlap), distinct, every_n, '
                        'random, manual (from camera_selection.json), or off (default: off)')
    if include_scope:
        p.add_argument('--coverage-scope', choices=('all', 'export_only'), default='all',
                       help='Where the selected image subset applies: all (colorization + 3DGS + dense/mesh) '
                            'or export_only (3DGS + dense/mesh only, keeping all images for colorization)')
    p.add_argument('--coverage-overlap', type=percentage_0_100, default=65.0,
                   help='Maximum overlap score %% before suppressing redundant cameras in auto/distinct modes (default: 65)')
    p.add_argument('--coverage-views', type=positive_int, default=3,
                   help='Target multi-view observations per surface voxel in auto mode (default: 3)')
    p.add_argument('--coverage-target', type=percentage_pos_100, default=95.0,
                   help='Target weighted surface coverage %% in auto mode (default: 95)')
    p.add_argument('--coverage-every-n', type=positive_int, default=2,
                   help='Stride N when --coverage-mode every_n is active (default: 2)')
    p.add_argument('--coverage-percent', type=percentage_pos_100, default=50.0,
                   help='Percentage of images when --coverage-mode random is active (default: 50)')
    p.add_argument('--coverage-max-images', type=positive_int, default=None,
                   help='Optional hard cap on selected images')
    p.add_argument('--coverage-min-distance', type=nonnegative, default=None,
                   help='Optional minimum distance in meters between selected camera centres')
    p.add_argument('--coverage-selection', type=Path, default=None,
                   help='Path to camera_selection.json for --coverage-mode manual (default: <output>/camera_selection.json)')


def bag_options(p):
    p.add_argument('--bag',type=Path,nargs='+',required=True,help='One merged bag, or non-overlapping split bags')
    p.add_argument('--scanner', '--preset', choices=['auto', 'raven', 'raven_max', 'eagle'], default='auto', help='Scanner preset (auto, raven, raven_max, eagle)')
    p.add_argument('--lidar-topic', default=None, help='LiDAR topic (default: auto-detected)')
    p.add_argument('--imu-topic', default=None, help='IMU topic (default: auto-detected)')
    p.add_argument('--image-topic', default=None, help='Camera topic (default: auto-detected)')
    p.add_argument('--lio',action='store_true',help='LiDAR + IMU, without camera measurements')
    p.add_argument('--time-field',default='timestamp')
    p.add_argument('--time-unit',choices=['seconds','milliseconds','microseconds','nanoseconds'],default='seconds')
    p.add_argument('--time-origin',choices=['first-point','header','relative'],default='first-point')


def parse(argv=None):
    p=argparse.ArgumentParser(prog=APP_NAME, description=f'{APP_NAME} - {APP_DESCRIPTION}')
    p.add_argument('--version', action='version', version=f'{APP_NAME} {__version__}')
    p.add_argument('--headless',action='store_true',help='Require a CLI command; never open the desktop UI')
    sub=p.add_subparsers(dest='command')
    gui=sub.add_parser('gui',help='Open desktop controls')
    gui.add_argument('--smoke-test', action='store_true', help=argparse.SUPPRESS)
    sub.add_parser('doctor',help='Report bundled engines and numerical runtime')
    download_masks = sub.add_parser('download-mask-resources',
                   help='Download and prepare resources for the selected RF-DETR mask backend')
    download_masks.add_argument('--backend', choices=('vulkan', 'tensorrt'), default='vulkan')
    video=sub.add_parser('extract-insv', help='Extract synchronized sharp lens frames using bundled PyAV')
    video.add_argument('--insv', '--video', dest='insv', type=Path, required=True, help='Path to .insv or .mp4 360 video')
    video.add_argument('--output', type=Path, required=True)
    video.add_argument('--fps', type=positive, default=2.)
    video_preview = sub.add_parser('extract-insv-frame',
                   help='Extract one synchronized sharp lens pair for a mask preview')
    video_preview.add_argument('--insv', '--video', dest='insv', type=Path, required=True, help='Path to .insv or .mp4 360 video')
    video_preview.add_argument('--secondary-insv', dest='secondary_insv', type=Path, default=None,
                               help='Optional secondary .insv file for dual-file cameras (Insta360 ONE RS 360)')
    video_preview.add_argument('--output', type=Path, required=True)
    video_preview.add_argument('--fps', type=positive, default=2.)
    video_preview.add_argument('--index', type=int, required=True,
                               help='Zero-based timeline slot to extract')
    gps=sub.add_parser('extract-gps', help='Extract GPS (INSV, scanner GPS .bag or RTK .bin/.nmea/.txt NMEA) and assess whether it supplies a trajectory')
    gps.add_argument('--insv', type=Path, nargs='+', required=True,
                     help='INSV videos, or scanner GPS_*.bag / RTK_*.bin / .nmea / .txt files')
    gps.add_argument('--lidar-bag', type=Path, default=None,
                     help='LiDAR bag whose clock scanner GPS times are placed on (default: LIDAR_*.bag beside the file)')
    gps.add_argument('--output', type=Path, required=True)
    gps.add_argument('--formats', nargs='+', choices=('geojson', 'gpx', 'csv'), default=None,
                     help='GPS output formats; report JSON is always written (default: CSV and GPX)')
    masks = sub.add_parser('mask-persons', help='Generate headless RF-DETR person masks for an image dataset')
    masks.add_argument('--dataset', type=Path, required=True)
    masks.add_argument('--model', '--mask-model', dest='model', type=Path,
                       help='Optional RF-DETR ONNX/engine model path (otherwise auto-discovered)')
    masks.add_argument('--threshold', type=unit_interval, default=0.35,
                       help='RF-DETR person confidence threshold (default: 0.35)')
    masks.add_argument('--margin', type=ratio, default=0.03)
    masks.add_argument('--mask-config', type=Path,
                       help='JSON mask settings (default: the rig profile mask_settings, if any)')
    masks.add_argument('--profile', default=None,
                       help='Rig profile id or JSON path whose mask_settings apply without --mask-config '
                            '(default: the profile marked is_default)')
    masks.add_argument('--backend', choices=('vulkan', 'tensorrt'), default='vulkan')
    photometric_fit = sub.add_parser('photometric-fit',
                   help='Fit per-camera photometric compensation parameters from a dataset')
    photometric_fit.add_argument('--dataset', type=Path, required=True)
    photometric_fit.add_argument('--output', type=Path,
                   help='Optional path for the fitted JSON (otherwise the fitter selects a default)')
    photometric_fit.add_argument('--masks-dir', type=Path,
                   help='Optional directory of masks to exclude invalid image regions')
    photometric_fit.add_argument('--sample-points', type=positive_int, default=50000)
    photometric_fit.add_argument('--max-observations', type=positive_int, default=500000)
    photometric_fit.add_argument('--mode', choices=('loglinear', 'ppisp-bilateral'), default='loglinear',
                   help='Photometric model to fit (default: loglinear)')
    geo=sub.add_parser('georeference', help='Calculate INSV GPS, georeference point clouds and COLMAP datasets, and export GeoJSON')
    geo.add_argument('--insv', '--video', dest='insv', type=Path, required=True, help='Path to Insta360 .INSV or .MP4 video')
    geo.add_argument('--output', type=Path, required=True, help='Output directory for georeferenced deliverables and GeoJSON')
    geo.add_argument('--cloud', type=Path, help='Optional point cloud (PCD/PLY/LAZ/LAS) to georeference')
    geo.add_argument('--colmap-dir', type=Path, help='Optional COLMAP dataset directory containing sparse/ and images/')
    geo.add_argument('--trajectory', type=Path, help='Optional SLAM or TUM trajectory file (.txt)')
    geo.add_argument('--crs', help='Projected target CRS (e.g. EPSG:31984, EPSG:32724; default auto-detected UTM/SIRGAS 2000)')
    geo.add_argument('--yaw-deg', type=float, help='Known rotation from local XY to grid E/N, counter-clockwise, in degrees (default: solved from the capture)')
    geo.add_argument('--street-bearing', type=float, help='True bearing of a street or long wall in the scan, measured on a map, in degrees clockwise from north; confirms the heading')
    geo.add_argument('--dt-sync', type=float, help='Time offset of this dataset, t_video = t_lidar + dt; lets GPS fixes be matched to the trajectory (default: what the project around the scan recorded)')
    geo.add_argument('--capture-origin', type=float, help='Seconds into the original capture where a trimmed video starts, when --insv is the untrimmed file (see the .timelapse.json beside the trimmed video)')
    geo.add_argument('--offline', action='store_true', help='Do not download aerial imagery (the request reveals the site location to the imagery provider)')
    geo.add_argument('--shift-e', type=float, default=0.0, help='Delta Easting shift in meters')
    geo.add_argument('--shift-n', type=float, default=0.0, help='Delta Northing shift in meters')
    geo.add_argument('--shift-z', type=float, default=0.0, help='Delta Elevation shift in meters')
    geo.add_argument('--orthophoto', action='store_true', help='Generate high-resolution georeferenced orthophoto')
    geo.add_argument('--ortho-gsd', type=float, default=0.05, help='Orthophoto GSD resolution in meters/pixel (default: 0.05)')
    geo.add_argument('--no-geojson', action='store_true', help='Skip exporting GeoJSON deliverables')
    geo.add_argument('--no-cloud', action='store_true', help='Skip point cloud georeferencing')
    geo.add_argument('--no-colmap', action='store_true', help='Skip COLMAP dataset georeferencing and geotagging (photos are tagged in place, only when north is resolved)')
    info=sub.add_parser('inspect-bag',help='List bag topics without ROS')
    info.add_argument('--bag',type=Path,nargs='+',required=True)
    export=sub.add_parser('export-bag',help='Convert bags to native FLV2 input')
    bag_options(export);export.add_argument('--output',type=Path,required=True)
    slam=sub.add_parser('slam',help='Run native FAST-LIVO2 directly from bags')
    bag_options(slam)
    slam.add_argument('--config',type=Path,default=None)
    slam.add_argument('--camera',type=Path,default=None)
    slam.add_argument('--image-bag',dest='image_bag_path',type=Path,default=None,help='Optional path to IMAGE_*.bag for VIO')
    slam.add_argument('--calib','--calib-json',dest='calib_json',type=Path,default=None,help='Optional calibration JSON file')
    slam.add_argument('--output',type=Path,required=True)
    slam.add_argument('--threads',type=int,choices=range(1,257),metavar='1..256',default=min(4,os.cpu_count() or 1))
    cal=sub.add_parser('calibrate',help='Refine the rig and time offset of a processed dataset (photometric), without colorizing')
    cal.add_argument('--dataset',type=Path,required=True)
    cal.add_argument('--calib','--calib-json',type=Path,help='Initial calibration (default: the hardware profile)')
    cal.add_argument('--profile',default=None,help='Hardware rig profile id or JSON path (prior and plausibility reference)')
    cal.add_argument('--dt',type=finite,help='Initial time offset in the SLAM reference (default: from the initial calibration)')
    cal.add_argument('--fix-dt',action='store_true',help='Keep --dt fixed and refine the mount only')
    cal.add_argument('--masks-dir',type=Path,help='Person masks of this dataset (white = keep)')
    cal.add_argument('--frames',type=int,default=30,help='Frames per camera used by the fit (default: 30)')
    cal.add_argument('--third-camera',type=Path,default=None,
                     help='Auxiliary cameras to refine as separate bodies (default: <dataset>/third_camera_calibrated.json if present)')
    cal.add_argument('--coarse',action='store_true',
                     help='New rig: wide time-offset scan and mount rotation grid before the fine solve (profile from the wizard / measurements)')
    cal.add_argument('--coarse-dt-window',type=finite,default=10.0,help='Half-width in seconds of the coarse time-offset scan (default: 10)')
    cal.add_argument('--save-profile',metavar='NAME',default=None,help='Save an accepted result as a new rig profile with this name')
    cal.add_argument('--report',type=Path,default=None,help='Also write the JSON summary to this file')
    add_rig_refine_option(cal)
    pba=sub.add_parser('refine-3dgs-poses',help='Bundle-adjust the direct poses of a COLMAP/3DGS export against the SfM tracks, held to the LiDAR trajectory')
    pba.add_argument('--dataset',type=Path,required=True,help='Processed output folder (holds sparse/0 from the SfM stage)')
    pba.add_argument('--colmap',type=Path,default=None,help='COLMAP/3DGS export to adjust (default: <dataset>/colmap_3dgs)')
    pba.add_argument('--tracks',type=Path,default=None,help='SfM model with the feature tracks (default: <dataset>/sparse/0)')
    pba.add_argument('--prior-pos-cm',type=finite,default=3.0,help='LiDAR pose prior, position sigma in cm (default: 3)')
    pba.add_argument('--prior-rot-deg',type=finite,default=0.5,help='LiDAR pose prior, rotation sigma in degrees (default: 0.5)')
    pba.add_argument('--max-error-px',type=finite,default=4.0,help='Final inlier reprojection error in pixels (default: 4)')
    prof=sub.add_parser('profile',help='List, inspect, create and validate hardware rig profiles')
    prof_sub=prof.add_subparsers(dest='profile_command',required=True)
    prof_sub.add_parser('list',help='Bundled and user profiles (the default first)')
    prof_show=prof_sub.add_parser('show',help='Print a profile as v2 JSON')
    prof_show.add_argument('profile')
    prof_validate=prof_sub.add_parser('validate',help='Check a profile or calibration JSON')
    prof_validate.add_argument('file',type=Path)
    prof_import=prof_sub.add_parser('import',help='Copy a profile or calibration JSON into the user profiles')
    prof_import.add_argument('file',type=Path)
    prof_import.add_argument('--name',default=None)
    prof_export=prof_sub.add_parser('export',help='Write a profile to a file')
    prof_export.add_argument('profile')
    prof_export.add_argument('file',type=Path)
    prof_create=prof_sub.add_parser('create',help='New profile from a calibration result (e.g. rig_calibration_photometric.json)')
    prof_create.add_argument('--from-calibration',type=Path,required=True)
    prof_create.add_argument('--name',required=True)
    prof_create.add_argument('--base',default=None,help='Profile the calibration started from (scanner, priors)')
    prof_new=prof_sub.add_parser('new',help='New rig from a camera model and a measured mount (then run calibrate --coarse)')
    prof_new.add_argument('--name',required=True)
    prof_new.add_argument('--camera',required=True,help='Camera catalogue id (see: profile cameras)')
    prof_new.add_argument('--scanner',choices=('raven','raven_max','eagle','generic'),default='generic')
    prof_new.add_argument('--scanner-model',default='')
    prof_new.add_argument('--offset-cm',type=finite,nargs=3,default=(0.0,0.0,0.0),metavar=('X','Y','Z'),
                          help='Camera centre in the LiDAR frame (x forward, y left, z up), centimetres')
    prof_new.add_argument('--orientation',default='lens_forward',help='Mount orientation preset (see: profile cameras)')
    prof_new.add_argument('--rpy',type=finite,nargs=3,default=(0.0,0.0,0.0),metavar=('ROLL','PITCH','YAW'),
                          help='Extra mount rotation in degrees')
    prof_new.add_argument('--width',type=int,default=None)
    prof_new.add_argument('--height',type=int,default=None)
    prof_new.add_argument('--set-default',action='store_true')
    prof_default=prof_sub.add_parser('set-default',help='Use this profile when none is given')
    prof_default.add_argument('profile')
    prof_sub.add_parser('cameras',help='Camera catalogue and mount orientation presets for "profile new"')
    color=sub.add_parser('colorize',help='Run the existing calibration and colorization pipeline')
    color.add_argument('--dataset',type=Path,required=True)
    color.add_argument('--method',choices=['sfm','direct','all','trajectory','reconstruction'],default='direct')
    color.add_argument('--fps',type=positive,default=2.)
    color.add_argument('--calib','--calib-json',type=Path)
    color.add_argument('--dt',type=finite)
    color.add_argument('--photo-alignment',action='store_true',
                       help='direct method: first align the fisheye photos on the SfM tracks and the scan and remove their '
                            'rolling shutter')
    color.add_argument('--run-spirula',action='store_true')
    color.add_argument('--recalibrate-from-sfm',action='store_true')
    add_mask_options(color)
    add_photometric_options(color)
    color.add_argument('--third-camera', type=Path, default=None,
                       help='Optional path to third camera JSON configuration, video file, or image folder')
    add_rig_options(color)
    add_coverage_options(color, include_scope=False)
    wf=sub.add_parser('workflow',help='Run end-to-end processing: Bag + INSV -> SLAM -> Sync -> Colorize -> Deliverables')
    wf.add_argument('--bag',type=optional_path,default=None,help='LiDAR ROS bag file (optional when reusing an existing .lc360 project)')
    wf.add_argument('--insv', '--video', dest='insv', type=optional_path, nargs='?', const=None, required=False, default=None, help='Insta360 video file (.insv) or 360 equirectangular video (.mp4)')
    wf.add_argument('--secondary-insv', dest='secondary_insv', type=optional_path, nargs='?', const=None, default=None, help='Optional secondary .insv file for dual-file cameras (Insta360 ONE RS 360)')
    wf.add_argument('--output',type=optional_path,default=None,help='Output directory for deliverables (optional when --project is given)')
    wf.add_argument('--project',dest='project_file',type=optional_path,default=None,help='Single-file .lc360 project archive to load and update')
    wf.add_argument('--deliverables-dir',dest='deliverables_dir',type=optional_path,default=None,help='External folder for final deliverables when using --project (default: <project_stem>_deliverables)')
    wf.add_argument('--scanner', '--preset', choices=['auto', 'raven', 'raven_max', 'eagle'], default='auto', help='Scanner preset (auto, raven, raven_max, eagle)')
    wf.add_argument('--lidar-topic', default=None, help='LiDAR topic (default: auto-detected)')
    wf.add_argument('--imu-topic', default=None, help='IMU topic (default: auto-detected)')
    wf.add_argument('--lio',action='store_true',default=True,help='LiDAR + IMU SLAM')
    wf.add_argument('--vio', action='store_false', dest='lio', help='LiDAR + camera + IMU SLAM')
    wf.add_argument('--threads',type=int,default=min(4,os.cpu_count() or 1))
    wf.add_argument('--fps',type=positive,default=2.)
    wf.add_argument('--method',choices=['direct','sfm','all','trajectory','reconstruction'],default='direct')
    wf.add_argument('--calib','--calib-json',type=Path)
    wf.add_argument('--dt',type=finite)
    wf.add_argument('--recalibrate',action='store_true',default=True,help='Auto-recalibrate spatial extrinsics from SfM')
    wf.add_argument('--no-recalibrate',action='store_false',dest='recalibrate')
    wf.add_argument('--revisit-refinement',action='store_true',default=False,help='Enable global pose graph SLAM / revisit optimization (Loop Closure)')
    wf.add_argument('--no-revisit-refinement',action='store_false',dest='revisit_refinement')
    wf.add_argument('--rebuild',nargs='+',choices=('slam','sfm','colorize','colmap','dense','mesh'),default=(),
                    help='Recompute these stages even when cached outputs exist')
    wf.add_argument('--no-photo-alignment',action='store_false',dest='photo_alignment',
                    help='Color the cloud and export the 3DGS dataset from the photos, poses and lenses as calibrated, without '
                         'aligning the fisheye photos on the SfM tracks and the scan and removing their rolling shutter first')
    wf.add_argument('--densify',choices=('off','roma','openmvs'),default='off',
                    help='openmvs: dense photogrammetry on the fisheye photos, guided by the LiDAR (colmap_3dgs/dense_openmvs; needs the optional OpenMVS fisheye build). roma: RoMa v2 dense matching on the 3DGS export, added to its seed only in LiDAR gaps (colmap_3dgs/densify)')
    wf.add_argument('--densify-preset',choices=('fast','balanced','high'),default='balanced')
    wf.add_argument('--dense-quality',choices=('draft','balanced','high','full'),default='balanced',
                    help='Photo size of --densify openmvs: 1024, 1664, 2496 or 3328 px')
    wf.add_argument('--dense-mesh',choices=('glb','obj','ply'),default=None,
                    help='with --densify openmvs: also build a surface mesh. glb/obj: textured from the fisheye photos; ply: without texture')
    wf.add_argument('--optimize-glb',action='store_true',default=False,
                    help='with --dense-mesh glb: compress geometry with Draco and textures with high-quality WebP (keeps resolution)')
    wf.add_argument('--keep-dense-work',action='store_true',
                    help='with --densify openmvs: keep prepared photos and .dmap files in dense_openmvs/work for future reuse')
    wf.add_argument('--slam-profile',choices=('timelapse','classic'),default='timelapse',
                    help='FAST-LIVO2 settings for Raven timelapse captures: timelapse = surface 0.06 m / map 0.20 m; '
                         'classic = 0.10 m / 0.60 m / 2 layers (the 27/09/2026 CASA 374 settings)')
    wf.add_argument('--slam-dir',type=Path,default=None,
                    help='use this existing SLAM output (pcd/all_raw_points.pcd + result/*.txt) instead of running FAST-LIVO2')
    wf.add_argument('--trim-start', type=float, default=0.0, help='Seconds to trim from beginning of dataset')
    wf.add_argument('--trim-end-at', type=float, default=0.0, help='Keep the dataset only until this time (s from the start); overrides --trim-end')
    wf.add_argument('--trim-end', type=float, default=0.0, help='Seconds to trim from end of dataset')
    wf.add_argument('--trim-time-base', choices=('lidar', 'video-playback'), default='lidar',
                    help='Whether --trim-start/--trim-end-at/--trim-end are in LiDAR real seconds or video playback seconds (useful for timelapses)')
    wf.add_argument('--image-bag',dest='image_bag_path',type=Path,default=None,help='Optional path to IMAGE_*.bag for camera frame extraction')
    wf.add_argument('--use-image-bag',action='store_true',default=False,help='Extract and include camera images from the ROS bag in colorization and 3DGS')
    wf.add_argument('--run-spirula',action='store_true',default=False,help='Run Spirula SfM if not already built')
    wf.add_argument('--sfm-matcher',choices=('sift','aliked-lightglue'),default=None,help='SfM matcher (default sift)')
    wf.add_argument('--export-ply',action='store_true',default=False)
    wf.add_argument('--export-pcd',action='store_true',default=False)
    wf.add_argument('--export-colmap',action='store_true',default=False)
    wf.add_argument('--colmap-export-dir', type=Path,
                    help='Write the COLMAP export to a new directory; existing targets are rejected')
    from raven_app.seed_export import validate_seed_percent
    wf.add_argument('--seed-percent', type=validate_seed_percent, default=100.0,
                    help='Percentage of LiDAR points exported as the 3DGS seed (default: 100)')
    wf.add_argument('--process-gps', action='store_true', help='Extract GPS metadata automatically; does not infer cloud placement')
    wf.add_argument('--gps-file', type=Path, default=None,
                    help='Scanner GPS_*.bag or RTK_*.bin/.nmea/.txt (default: found beside the LiDAR bag); implies --process-gps')
    wf.add_argument('--gps-formats', nargs='+', choices=('geojson', 'gpx', 'csv'),
                    default=('geojson', 'gpx', 'csv'), help='Selected GPS deliverables')
    wf.add_argument('--geo-formats', nargs='+', choices=('laz', 'las', 'ply', 'pcd', 'geojson'),
                    default=('laz', 'geojson'), help='Automatic georeferenced cloud formats')
    wf.add_argument('--third-camera', type=Path, default=None,
                    help='Optional path to third camera JSON configuration, video file, or image folder')
    add_mask_options(wf)
    add_photometric_options(wf)
    add_rig_options(wf)
    add_coverage_options(wf, include_scope=True)
    
    # MCP Server
    mcp = sub.add_parser('mcp', help='Run native Model Context Protocol (MCP) server for AI agent automation')
    mcp.add_argument('--transport', choices=('stdio',), default='stdio', help='Transport protocol (default: stdio)')

    # OTA Remote Updates
    update = sub.add_parser('update', help='Check, download, or install remote OTA updates from GitHub Releases')
    update.add_argument('action', choices=('check', 'download', 'install'), default='check', nargs='?',
                        help='Action to perform (default: check)')
    update.add_argument('--repo', default=None, help='Optional GitHub owner/repo override')
    update.add_argument('--output', type=Path, default=None, help='Output path for downloaded archive')
    update.add_argument('--no-restart', action='store_true', help='Do not restart application after install')

    # Bug Report & Feedback
    feedback = sub.add_parser('feedback', aliases=['bug-report'], help='Submit bug report or feature feedback with diagnostics')
    feedback.add_argument('--title', required=True, help='Summary of bug or feature')
    feedback.add_argument('--description', required=True, help='Detailed explanation')
    feedback.add_argument('--category', choices=('bug', 'feature', 'question'), default='bug', help='Feedback category')
    feedback.add_argument('--steps', default='', help='Reproduction steps')
    feedback.add_argument('--contact', default='', help='Optional email/user handle')
    feedback.add_argument('--browser', action='store_true', help='Open pre-filled issue in default web browser')
    feedback.add_argument('--export-bundle', type=Path, default=None, help='Export diagnostic zip bundle to file')

    # Project export & workspace cleanup
    exp = sub.add_parser('export', help='Export extra formats (.lc360 package, PCD, LAZ/LAS, dense, COLMAP, LichtFeld, RealityScan, Metashape, georef, GPS, trajectory) from a project')
    exp.add_argument('--project', type=Path, required=True, help='Single-file .lc360 project or workspace folder (contains project.json)')
    exp.add_argument('--formats', nargs='+', required=True,
                     help='lc360 pcd laz las dense_ply dense_laz dense_las dense_pcd textured_mesh colmap lichtfeld lichtfeld_mcap realityscan metashape georef gps trajectory')
    exp.add_argument('--dest', type=Path, default=None, help='Destination folder (default: <project>/exports)')
    exp.add_argument('--camera-selection', type=Path, default=None,
                     help='Optional camera_selection.json to filter exported COLMAP/3DGS images')
    exp.add_argument('--build-missing', action='store_true', default=False,
                     help='Automatically run only the missing OpenMVS dense/mesh step(s) needed for the requested formats')
    exp.add_argument('--dense-quality', choices=('draft', 'balanced', 'high', 'full'), default='balanced',
                     help='OpenMVS quality when --build-missing builds dense cloud or mesh (default: balanced)')
    exp.add_argument('--mesh-format', choices=('glb', 'obj'), default='glb',
                     help='Textured mesh format when building or exporting textured_mesh (default: glb)')
    exp.add_argument('--optimize-glb', action='store_true', default=False,
                     help='Compress exported/built GLB mesh with Draco geometry and WebP textures')
    exp.add_argument('--lichtfeld-max-points', type=int, default=2_000_000,
                     help='Maximum LiDAR seed surfels for lichtfeld export (0 = unlimited, default: 2000000)')
    exp.add_argument('--mcap-bag', type=Path, default=None,
                     help='Override input .bag path for lichtfeld_mcap export')
    exp.add_argument('--mcap-fps', type=float, default=None,
                     help='Optional INSV frame extraction FPS for lichtfeld_mcap export (default: reuse existing frames)')
    exp.add_argument('--mcap-rotate-180', choices=('auto', 'always', 'never'), default='auto',
                     help='Rotate upside-down fisheye frames by 180 deg for lichtfeld_mcap export (default: auto)')
    exp.add_argument('--clean-caches', action='store_true', default=False,
                     help='Prune intermediate caches from a folder workspace after export')
    clean = sub.add_parser('clean', help='Audit or prune intermediate processing caches from a workflow output folder while keeping core .lc360 assets')
    clean.add_argument('--project', type=Path, required=True, help='Output folder of a workflow run')
    clean.add_argument('--dry-run', action='store_true', help='Report what would be removed and disk space freed without deleting anything')
    clean.add_argument('--keep-old-slam', action='store_true', help='Keep superseded SLAM folders alongside the active SLAM')
    dense = sub.add_parser('dense', help='Dense photogrammetry (OpenMVS, fisheye + pinhole photos, LiDAR-guided) of a 3DGS/COLMAP export')
    dense.add_argument('--colmap', type=Path, required=True, help='The colmap_3dgs folder of a run')
    dense.add_argument('--camera-selection', type=Path, default=None,
                       help='Optional camera_selection.json to limit photos used for OpenMVS densification and meshing')
    dense.add_argument('--coverage-mode', choices=('off', 'auto', 'distinct', 'every_n', 'random'), default='off',
                       help='Optionally select a subset of photos by coverage before OpenMVS densification (default: off)')
    dense.add_argument('--coverage-overlap', type=percentage_0_100, default=65.0)
    dense.add_argument('--coverage-views', type=positive_int, default=3)
    dense.add_argument('--coverage-every-n', type=positive_int, default=2)
    dense.add_argument('--coverage-percent', type=percentage_pos_100, default=50.0)
    sel = sub.add_parser('select-cameras',
                         help='Select an optimal post-SfM image subset by coverage, overlap, stride, random %%, or 3D cropbox')
    sel.add_argument('--dataset', type=Path, required=True,
                     help='Run output folder, colmap_3dgs folder, or .lc360 project folder')
    sel.add_argument('--mode', choices=('auto', 'distinct', 'every_n', 'random', 'cropbox'), default='auto')
    sel.add_argument('--overlap', type=percentage_0_100, default=65.0,
                     help='Max overlap score %% for auto/distinct modes (default: 65)')
    sel.add_argument('--views-per-point', type=positive_int, default=3,
                     help='Target multi-view redundancy per surface voxel in auto mode (default: 3)')
    sel.add_argument('--target-coverage', type=percentage_pos_100, default=95.0,
                     help='Target weighted surface coverage %% in auto mode (default: 95)')
    sel.add_argument('--every-n', type=positive_int, default=2, help='Stride N for every_n mode (default: 2)')
    sel.add_argument('--percent', type=percentage_pos_100, default=50.0, help='Percentage for random mode (default: 50)')
    sel.add_argument('--seed', type=int, default=42, help='Random seed for random mode (default: 42)')
    sel.add_argument('--max-images', type=positive_int, default=None, help='Optional cap on selected images')
    sel.add_argument('--min-distance', type=nonnegative, default=None, help='Optional minimum distance in meters between selected cameras')
    sel.add_argument('--cropbox', type=finite, nargs=6, default=None,
                     metavar=('XMIN', 'YMIN', 'ZMIN', 'XMAX', 'YMAX', 'ZMAX'),
                     help='Optional 3D bounding box filter in world coordinates')
    sel.add_argument('--cropbox-coverage', type=percentage_0_100, default=25.0,
                     help='Minimum projected cropbox coverage %% (default: 25)')
    sel.add_argument('--cameras', nargs='+', default=None,
                     help='Optional camera stream names to include (e.g. cam0 cam1)')
    sel.add_argument('--no-prefer-sharp', action='store_true',
                     help='Do not prioritize locally sharper frames when breaking overlap ties')
    sel.add_argument('--keep-rig-pairs', action='store_true',
                     help='Keep cam0/cam1 front+rear lens pairs together')
    sel.add_argument('--output', type=Path, default=None,
                     help='Output JSON path (default: <dataset>/camera_selection.json)')
    sel.add_argument('--export-colmap', type=Path, default=None,
                     help='Optional destination folder to write a filtered COLMAP/3DGS dataset')
    sel.add_argument('--dry-run', action='store_true', help='Print metrics without writing camera_selection.json')
    dense.add_argument('--output', type=Path, default=None, help='Default: <colmap>/dense_openmvs')
    dense.add_argument('--openmvs', type=Path, default=None, help='DensifyPointCloud of the fisheye build (default: Settings)')
    dense.add_argument('--quality', choices=('draft', 'balanced', 'high', 'full'), default='balanced')
    dense.add_argument('--mode', choices=('fused', 'photo'), default='fused',
                       help='fused: photo points plus LiDAR points where the photos have gaps; photo: photo points only')
    dense.add_argument('--mesh', choices=('glb', 'obj', 'ply'), default=None,
                       help='Also build a surface mesh. glb/obj: textured from the photos; ply: without texture')
    dense.add_argument('--optimize-glb', action='store_true', default=False,
                       help='With --mesh glb: compress geometry with Draco and textures with high-quality WebP (keeps resolution)')
    dense.add_argument('--normals', type=Path, default=None,
                       help='Normal maps of the photos (as Spirula Studio writes them) that smooth the mesh; default: <colmap>/normals, if any')
    dense.add_argument('--no-normals', action='store_true', help='Do not smooth the mesh with normal maps')
    dense.add_argument('--no-lidar', action='store_true', help='Use the scan only to choose neighbour photos, not to guide the depths')
    dense.add_argument('--no-refine', action='store_true',
                       help="Use the export's poses and lenses as they are; do not align the photos and remove their rolling shutter first")
    dense.add_argument('--run', type=Path, default=None,
                       help='Run folder with the feature tracks and the trajectory (default: the folder that holds --colmap)')
    dense.add_argument('--keep-work', action='store_true', help='Keep the resampled photos and OpenMVS depth maps (.dmap) for reuse')
    dense.add_argument('--no-reuse-dmaps', action='store_true', help='Recompute OpenMVS depth maps even if matching cached .dmap files exist')
    dense.add_argument('--export-sky-masks', action='store_true', help='Also export per-photo sky masks in original image coordinates under <output>/sky_masks')
    dense.add_argument('--combine-sky-masks', action='store_true', help='Merge OpenMVS sky masks into <colmap>/masks for 3DGS/photogrammetry reuse')
    dense.add_argument('--export-depths', action='store_true', help='Decode and export OpenMVS metric depth maps (16-bit mm PNG) under <output>/depths')
    dense.add_argument('--export-normals', action='store_true', help='Decode and export OpenMVS camera-space normal maps (8-bit RGB PNG) under <output>/normals')
    photo = sub.add_parser('photogrammetry-export',
                           help='Export the fisheye photos, masks, poses and LiDAR for RealityScan or Metashape (optional, not bundled)')
    photo.add_argument('--program', choices=('realityscan', 'metashape'), required=True)
    photo.add_argument('--colmap', type=Path, required=True, help='The colmap_3dgs folder of a run')
    photo.add_argument('--output', type=Path, default=None, help='Default: <colmap>/<program>')
    photo.add_argument('--open', action='store_true', help='Open the result in the installed program')

    lfs = sub.add_parser('lichtfeld-export',
                         help='Export a COLMAP dataset tailored for LichtFeld Studio (--profile lidar)')
    lfs.add_argument('--colmap', type=Path, required=True, help='The colmap_3dgs folder of a run')
    lfs.add_argument('--output', type=Path, default=None, help='Default: <colmap>/lichtfeld')
    lfs.add_argument('--max-points', type=int, default=2_000_000,
                     help='Maximum LiDAR seed points via voxel downsampling (0 disables, default: 2000000)')
    lfs.add_argument('--voxel-size', type=float, default=None,
                     help='Optional explicit voxel size in meters before capping')
    lfs.add_argument('--no-visual-anchors', action='store_true',
                     help='Skip exporting sparse/0/points3D_visual.ply Zone-B visual landmarks')
    lfs.add_argument('--no-masks', action='store_true',
                     help='Skip copying/linking image masks')

    lfs_mcap = sub.add_parser(
        'lichtfeld-mcap-export',
        help='Export Raven .bag + synced 360 frames as a Tersus-compatible MCAP for LichtFeld Studio LiDAR SLAM',
    )
    lfs_mcap.add_argument('--project', type=Path, required=True,
                          help='LidarCamera360 project folder (or path to .bag)')
    lfs_mcap.add_argument('--bag', type=Path, default=None, help='Override input .bag path')
    lfs_mcap.add_argument('--calib', type=Path, default=None, help='Override calibration JSON path')
    lfs_mcap.add_argument('--images', type=Path, default=None, help='Override images/ directory (with frames.json)')
    lfs_mcap.add_argument('--dt-sync', type=float, default=None, help='Override dt_sync_seconds')
    lfs_mcap.add_argument('--masks-dir', type=Path, default=None,
                          help='Override masks/ directory containing cam0/ and cam1/ PNG masks')
    lfs_mcap.add_argument('--insv', type=Path, default=None,
                          help='Optional .insv video path to extract frames directly')
    lfs_mcap.add_argument('--insv-secondary', type=Path, default=None,
                          help='Optional secondary _10_.insv file for dual-file Insta360 rigs')
    lfs_mcap.add_argument('--fps', type=float, default=None,
                          help='Extract frames directly from .insv at this FPS (e.g. 2.0 or 3.0) instead of reusing images/frames.json')
    lfs_mcap.add_argument('--sharp-window', type=int, default=5,
                          help='Sharp-frame selection window when extracting from .insv (default: 5)')
    lfs_mcap.add_argument('--jpeg-quality', type=int, default=98,
                          help='JPEG quality for rotated/extracted frames (default: 98)')
    lfs_mcap.add_argument('--no-masks', action='store_true',
                          help='Do not export per-frame masks alongside the MCAP')
    lfs_mcap.add_argument('--rotate-180', choices=('auto', 'always', 'never'), default='auto',
                          help='Rotate upside-down fisheye frames & calibration by 180 deg (default: auto from IMU gravity)')
    lfs_mcap.add_argument('--output', type=Path, default=None, help='Default: <project>/lichtfeld_mcap')
    lfs_mcap.add_argument('--max-pairs', type=int, default=0, help='Optional limit on stereo pairs (0 = all)')

    lfs_calib = sub.add_parser(
        'lichtfeld-apply-slam-calib',
        help='Recover refined rigid extrinsics from LichtFeld SLAM COLMAP output and update rig calibration JSON',
    )
    lfs_calib.add_argument('--slam-dir', type=Path, required=True,
                           help='LichtFeld SLAM COLMAP output folder containing sparse/0/images.bin')
    lfs_calib.add_argument('--mcap-dir', type=Path, required=True,
                           help='MCAP export folder containing info/calibration.json and mcap_export_report.json')
    lfs_calib.add_argument('--calib', type=Path, default=None,
                           help='Source LidarCamera360 calibration JSON (default: from mcap_export_report.json)')
    lfs_calib.add_argument('--trajectory', type=Path, default=None,
                           help='Optional LiDAR trajectory .txt for Hand-Eye LiDAR-to-camera alignment')
    lfs_calib.add_argument('--output', type=Path, default=None,
                           help='Output calibration JSON path (default: <project>/rig_calibration_lfs_refined.json)')
    lfs_calib.add_argument('--in-place', action='store_true',
                           help='Overwrite source calibration JSON (saving a .pre_lfs_slam.bak.json backup first)')

    opt_glb = sub.add_parser('optimize-glb', help='Compress a .glb mesh with Draco geometry and WebP textures')
    opt_glb.add_argument('input', type=Path, help='Input .glb file')
    opt_glb.add_argument('-o', '--output', type=Path, default=None, help='Output .glb path (default: overwrite input)')
    opt_glb.add_argument('--quality', type=int, default=92, help='WebP texture quality 1-100 (default: 92)')
    opt_glb.add_argument('--max-texture-size', type=int, default=None,
                         help='Optional max texture dimension in px (default: keep original resolution)')
    opt_glb.add_argument('--no-draco', action='store_true', help='Skip Draco geometry compression')
    trim = sub.add_parser('trim', help='Trim synchronized ROS bag and 360 video from start and end')
    trim.add_argument('--bag', type=Path, required=True, help='Path to input ROS bag (.bag)')
    trim.add_argument('--insv', '--video', dest='insv', type=Path, required=True, help='Path to input 360 video (.insv / .mp4)')
    trim.add_argument('--output', type=Path, required=True, help='Output directory for trimmed dataset')
    trim.add_argument('--trim-start', type=float, default=0.0, help='Seconds to trim from start (default: 0.0)')
    trim.add_argument('--trim-end-at', type=float, default=0.0, help='Keep the dataset only until this time (s from the start); overrides --trim-end')
    trim.add_argument('--trim-end', type=float, default=0.0, help='Seconds to trim from end (default: 0.0)')
    trim.add_argument('--dt', dest='dt_sync', type=float, default=None, help='Manual time sync offset (seconds; auto-computed if omitted)')

    # Dataset Chunking (Overlapping Chunks)
    chunk = sub.add_parser('chunk', help='Divide dataset into overlapping chunks with temporal interpolation')
    chunk.add_argument('--bag', type=Path, required=True, help='Path to input ROS bag (.bag)')
    chunk.add_argument('--insv', '--video', dest='insv', type=Path, required=True, help='Path to input 360 video (.insv / .mp4)')
    chunk.add_argument('--output', type=Path, required=True, help='Output directory for chunks')
    chunk.add_argument('--chunk-duration', type=float, default=300.0, help='Duration of each chunk in seconds (default: 300.0)')
    chunk.add_argument('--chunks', dest='num_chunks', type=int, default=0, help='Number of chunks wanted (overrides --chunk-duration)')
    chunk.add_argument('--overlap', type=float, default=30.0, help='Overlap duration shared between consecutive chunks in seconds (default: 30.0)')
    chunk.add_argument('--trim-start', type=float, default=0.0, help='Optional initial seconds to cut before chunking')
    chunk.add_argument('--trim-end-at', type=float, default=0.0, help='Keep the dataset only until this time (s from the start); overrides --trim-end')
    chunk.add_argument('--trim-end', type=float, default=0.0, help='Optional final seconds to cut before chunking')
    chunk.add_argument('--dt', dest='dt_sync', type=float, default=None, help='Manual time sync offset (seconds; auto-computed if omitted)')
    for cut_parser in (trim, chunk):
        cut_parser.add_argument('--trim-time-base', choices=('lidar', 'video-playback'), default='lidar',
                                help='Whether trim bounds are in LiDAR real seconds or video playback seconds (useful for timelapses)')
        cut_parser.add_argument('--secondary-insv', type=Path, default=None,
                                help='Rear-lens file of a dual-file camera (ONE RS / ONE R); a _10_ sibling of a _00_ file is found automatically')
        cut_parser.add_argument('--third-camera', type=Path, default=None,
                                help='Auxiliary camera JSON; each auxiliary video is cut too and a shifted third_camera.json is written next to the cut files')

    for command_parser in (color, wf):
        command_parser.add_argument('--no-vulkan', action='store_true', help='Use CPU colorization')

    cmp = sub.add_parser('compact', help='Inspect storage breakdown or compact a .lc360 project file')
    cmp.add_argument('--project', required=True, type=Path, help='Path to .lc360 project archive')
    cmp.add_argument('--dest', type=Path, default=None, help='Optional destination .lc360 path (default: compact in place)')
    cmp.add_argument('--dry-run', action='store_true', help='Show storage breakdown and projected savings without modifying the file')
    cmp.add_argument('--drop-dense', action='store_true', help='Remove cached dense_fused.ply / dense_photo.ply')
    cmp.add_argument('--drop-slam', action='store_true', help='Remove raw SLAM point cloud and logs')
    cmp.add_argument('--drop-sfm', action='store_true', help='Remove SfM sparse cache')
    cmp.add_argument('--drop-masks', action='store_true', help='Remove person/sky masks')
    cmp.add_argument('--drop-images', action='store_true', help='Remove canonical camera frames')
    cmp.add_argument('--keep-mesh', action='store_true', help='Keep embedded mesh/* files inside .lc360')
    cmp.add_argument('--keep-bakes', action='store_true', help='Keep embedded .pcd and georef/* bakes inside .lc360')
    cmp.add_argument('--no-recompress', action='store_true', help='Do not recompress uncompressed stored .ply clouds')

    a=p.parse_args(argv)
    if hasattr(a, 'method'):
        if a.method == 'trajectory': a.method = 'direct'
        elif a.method == 'reconstruction': a.method = 'sfm'
    if getattr(a, 'mask_persons', False) and getattr(a, 'masks_dir', None):
        p.error('--mask-persons and --masks-dir are mutually exclusive')
    if getattr(a, 'mask_config', None) and getattr(a, 'command', None) in ('colorize', 'workflow') and not a.mask_persons:
        p.error('--mask-config requires --mask-persons; existing masks use settings stored in their manifest')
    has_masks = getattr(a, 'mask_persons', False) or getattr(a, 'masks_dir', None)
    if (getattr(a, 'operator_radius', None) or 0) > 0 and not has_masks:
        p.error('--operator-radius requires --mask-persons or --masks-dir; removing a trajectory corridor can erase fixed objects')
    if hasattr(a, 'operator_radius') and a.operator_radius is None:
        a.operator_radius = DEFAULT_OPERATOR_RADIUS_M if has_masks else 0.0
    if getattr(a, 'photometric_params', None) is not None and getattr(a, 'photometric', 'off') == 'off':
        p.error('--photometric-params requires --photometric to be enabled')
    if getattr(a, 'command', None) == 'workflow':
        has_insv = bool(getattr(a, 'insv', None) is not None)
        has_img_bag = bool(getattr(a, 'use_image_bag', False))
        has_aux = bool(getattr(a, 'third_camera', None))
        if not (has_insv or has_img_bag or has_aux):
            p.error('workflow requires a camera source: specify --insv, --use-image-bag (with --image-bag), or --third-camera')
    if a.headless and a.command in (None,'gui'):p.error('--headless requires a processing or inspection command')
    return a


def export_options(a):
    opts = {k: getattr(a, k) for k in ('lidar_topic', 'imu_topic', 'image_topic', 'lio', 'time_field', 'time_unit', 'time_origin') if hasattr(a, k)}
    preset = getattr(a, 'scanner', 'auto')
    if preset == 'eagle':
        if not opts.get('lidar_topic'): opts['lidar_topic'] = '/livox/lidar'
        if not opts.get('imu_topic'): opts['imu_topic'] = '/livox/imu'
    elif preset in ('raven', 'raven_max'):
        if not opts.get('lidar_topic'): opts['lidar_topic'] = '/vanjee_722z'
        if not opts.get('imu_topic'): opts['imu_topic'] = '/vanjee_imu_packets'
    return opts


def run(a):
    if a.command in (None,'gui'):
        from raven_app.gui import launch
        if getattr(a, 'smoke_test', False):
            from PyQt6.QtWidgets import QApplication
            from PyQt6.QtCore import QTimer
            from raven_app.viewer_smoke import prepare_viewer_smoke, verify_viewer_smoke
            def verify(window):
                try:
                    viewer = prepare_viewer_smoke(window)
                except Exception as exc:
                    print(json.dumps({'gui_ready': False, 'error': str(exc)}), flush=True)
                    QApplication.instance().exit(2)
                    return
                def finish():
                    try:
                        report = verify_viewer_smoke(viewer)
                        report['gui_ready'] = window.isVisible() and not window.grab().isNull()
                        print(json.dumps(report), flush=True)
                        code = 0 if report['gui_ready'] else 2
                    except Exception as exc:
                        print(json.dumps({'gui_ready': False, 'error': str(exc)}), flush=True)
                        code = 2
                    viewer.close()
                    window.close()
                    QApplication.instance().exit(code)
                QTimer.singleShot(300, finish)
            return launch(on_ready=verify)
        return launch()
    if a.command == 'doctor':
        import numpy, scipy, cv2
        from raven_app.config import get_spirula_bin, validate_tool
        from raven_app.vulkan_engine import vulkan_status
        import av
        sp = get_spirula_bin()
        ok_sp, ver_sp = validate_tool("spirula", str(sp))
        report = {
            'version': __version__,
            'native_engine': str(engine()),
            'native_engine_exists': engine().is_file(),
            'numpy': numpy.__version__,
            'scipy': scipy.__version__,
            'opencv': cv2.__version__,
            'pyav': av.__version__,
            'photometric': {
                'modes': ['off', 'loglinear', 'ppisp-bilateral'],
                'schema': 2,
                'requires_torch': False,
            },
            'vulkan_colorizer': vulkan_status(),
            'spirula_path': str(sp),
            'spirula_ready': ok_sp
        }
        if engine().is_file():
            from raven_app.subprocess_utils import hidden_window_options
            probe = subprocess.run([str(engine()), '--version'], capture_output=True,
                                   text=True, **hidden_window_options())
            report['native_exit_code'] = probe.returncode
            report['native_version'] = probe.stdout.strip()
        print(json.dumps(report, indent=2))
        return 0 if report.get('native_exit_code') == 0 else 2
    if a.command == 'download-mask-resources':
        from raven_app.mask_resources import download_progress, ensure_resources
        model, backend_resource = ensure_resources(download_progress, backend=a.backend)
        print(json.dumps({'model': str(model), a.backend: str(backend_resource)}, ensure_ascii=False), flush=True)
        return 0
    if a.command=='extract-insv':
        from raven_app.video import extract_insv_frames_pyav
        return 0 if extract_insv_frames_pyav(a.insv, a.output, fps=a.fps) else 2
    if a.command=='extract-insv-frame':
        from raven_app.video import extract_video_preview_frame
        return 0 if extract_video_preview_frame(a.insv, a.output, a.index, fps=a.fps,
                                           secondary_insv_path=getattr(a, 'secondary_insv', None)) else 2
    if a.command=='extract-gps':
        from raven_app.insv_gps import export_gps
        if len({p.stem.casefold() for p in a.insv}) != len(a.insv):
            raise ValueError('INSV filenames must be unique within a batch')
        from raven_app.scanner_gps import NMEA_SUFFIXES, export_scanner_gps, read_scanner_gps
        from raven_app.bag_io import find_adjacent_lidar_bag
        reports = []
        for path in a.insv:
            if path.suffix.lower() == '.bag' or path.suffix.lower() in NMEA_SUFFIXES:
                lidar = a.lidar_bag or find_adjacent_lidar_bag(path)
                scanner = read_scanner_gps(path, lidar)
                reports.append(export_scanner_gps(scanner, a.output / path.stem, a.formats or ('csv', 'gpx')))
            else:
                reports.append(export_gps(path, a.output / path.stem, formats=a.formats))
        print(json.dumps(reports, indent=2, ensure_ascii=False, default=str))
        return 0 if all(r['valid_records'] for r in reports) else 2
    if a.command=='mask-persons':
        from raven_app.person_masks import generate_person_masks, resolve_mask_config
        masks_dir = generate_person_masks(
            a.dataset, model_path=a.model, threshold=a.threshold, margin=a.margin,
            mask_config=resolve_mask_config(a.mask_config, a.profile), backend=a.backend
        )
        print(json.dumps({'masks_dir': str(masks_dir)}, ensure_ascii=False))
        return 0
    if a.command=='photometric-fit':
        from raven_app.photometric import fit_dataset
        report = fit_dataset(
            a.dataset, output=a.output, masks_dir=a.masks_dir,
            sample_points=a.sample_points, max_observations=a.max_observations,
            mode=a.mode,
        )
        print(json.dumps({key: value for key, value in report.items() if key != 'views'},
                         indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if a.command=='compact':
        from raven_app.project_archive import plan_reduce_lc360_size, reduce_lc360_size
        plan = plan_reduce_lc360_size(a.project)
        if a.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        res = reduce_lc360_size(
            a.project,
            dest_archive=a.dest,
            drop_redundant_bakes=not a.keep_bakes,
            drop_mesh=not a.keep_mesh,
            drop_dense=a.drop_dense,
            drop_slam=a.drop_slam,
            drop_sfm=a.drop_sfm,
            drop_masks=a.drop_masks,
            drop_images=a.drop_images,
            recompress_clouds=not a.no_recompress,
        )
        print(json.dumps(res, indent=2))
        return 0
    if a.command=='export':
        from raven_app.project import cleanup_workspace, export_from_project
        include_images = None
        if getattr(a, 'camera_selection', None) is not None:
            from raven_app.camera_selector import load_camera_selection
            include_images = load_camera_selection(a.camera_selection)['selected_images']
        made = export_from_project(
            a.project,
            a.formats,
            a.dest,
            include_images=include_images,
            build_missing=bool(a.build_missing),
            dense_quality=a.dense_quality,
            mesh_format=a.mesh_format,
            optimize_glb=bool(a.optimize_glb),
            lichtfeld_max_points=int(a.lichtfeld_max_points),
            mcap_bag=a.mcap_bag.resolve() if getattr(a, 'mcap_bag', None) else None,
            mcap_fps=getattr(a, 'mcap_fps', None),
            mcap_rotate_180=str(getattr(a, 'mcap_rotate_180', 'auto')),
        )
        if a.clean_caches and Path(a.project).is_dir():
            cleanup_workspace(a.project)
        print(json.dumps(made, indent=2))
        return 0
    if a.command=='select-cameras':
        from raven_app.camera_selector import (
            SELECTION_FILE,
            export_filtered_colmap,
            load_dataset_cameras,
            save_camera_selection,
            select_cameras,
        )
        dataset = a.dataset.resolve()
        views, cloud_xyz, meta = load_dataset_cameras(dataset)
        if getattr(a, 'cameras', None):
            cam_filter = set(a.cameras)
            views = [v for v in views if v.cam in cam_filter]
        if not views:
            raise ValueError(f'No posed camera views found in {dataset}')
        cropbox = (a.cropbox[:3], a.cropbox[3:]) if a.cropbox is not None else None
        result = select_cameras(
            views,
            mode=a.mode,
            points_xyz=cloud_xyz,
            cropbox=cropbox,
            cropbox_coverage=a.cropbox_coverage,
            overlap_threshold=a.overlap,
            views_per_point=a.views_per_point,
            target_coverage_pct=a.target_coverage,
            every_n=a.every_n,
            percentage=a.percent,
            seed=a.seed,
            max_images=a.max_images,
            min_distance_m=a.min_distance,
            prefer_sharp=not a.no_prefer_sharp,
            keep_rig_pairs=a.keep_rig_pairs,
        )
        out_json = (a.output or (dataset / SELECTION_FILE)).resolve()
        if not a.dry_run:
            save_camera_selection(out_json, result)
        exported_colmap = None
        if a.export_colmap is not None:
            colmap_src = Path(meta['colmap_dir']) if meta.get('colmap_dir') else (
                dataset / 'colmap_3dgs' if (dataset / 'colmap_3dgs').is_dir() else dataset
            )
            exported_colmap = str(export_filtered_colmap(
                colmap_src, a.export_colmap.resolve(), result.selected_names,
                selection_report=result.to_dict(),
            ))
        summary = {
            'mode': result.mode,
            'pose_source': meta.get('pose_source'),
            'total_count': result.total_count,
            'selected_count': result.selected_count,
            'metrics': result.metrics,
            'selection_file': None if a.dry_run else str(out_json),
            'exported_colmap': exported_colmap,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    if a.command=='clean':
        from raven_app.project import audit_workspace, cleanup_workspace
        result = cleanup_workspace(
            a.project, remove_superseded_slam=not a.keep_old_slam, dry_run=a.dry_run
        )
        if a.dry_run:
            result['audit'] = audit_workspace(a.project)['totals_bytes']
        print(json.dumps(result, indent=2))
        return 0
    if a.command=='georeference':
        from raven_app.georeference import run_georeference
        report = run_georeference(
            a.insv, a.output,
            cloud=a.cloud,
            colmap_dir=a.colmap_dir,
            trajectory=a.trajectory,
            crs=a.crs,
            yaw_deg=a.yaw_deg,
            street_bearing_deg=a.street_bearing,
            dt_sync=a.dt_sync,
            capture_origin_s=a.capture_origin,
            allow_network=not a.offline,
            delta_easting_m=a.shift_e,
            delta_northing_m=a.shift_n,
            delta_elevation_m=a.shift_z,
            generate_orthophoto_file=a.orthophoto,
            ortho_gsd_m=a.ortho_gsd,
            export_geojson_files=not a.no_geojson,
            export_cloud_files=not a.no_cloud,
            export_colmap_files=not a.no_colmap,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 2 if report.get('status') == 'location_only' else 0
    if a.command=='inspect-bag':
        from raven_app.bag_io import inspect_bags
        missing = [str(p) for p in a.bag if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"Bag file not found: {', '.join(missing)}")
        print(json.dumps(inspect_bags(a.bag),indent=2));return 0
    if a.command=='export-bag':
        from raven_app.bag_io import export_bags
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('xb') as f: result=export_bags(a.bag,f,**export_options(a))
        print(json.dumps(result));return 0
    if a.command=='slam':
        from raven_app.bag_io import export_bags, detect_bag_topics, find_adjacent_image_bag
        from raven_app.workflow import prepare_fastlivo_config
        if not engine().is_file():raise FileNotFoundError('Native engine missing; run tools/build_windows.ps1')
        detected = detect_bag_topics(a.bag)
        lidar_t = a.lidar_topic or detected['lidar_topic']
        imu_t = a.imu_topic or detected['imu_topic']
        is_eagle = (getattr(a, 'scanner', 'auto') == 'eagle') or ('livox' in lidar_t.lower()) or (detected['scanner_type'] == 'eagle')

        raw_bags = a.bag if isinstance(a.bag, list) else [a.bag]
        image_bag = getattr(a, 'image_bag_path', None) or (find_adjacent_image_bag(raw_bags[0]) if not a.lio else None)
        if not a.lio:
            from raven_app.bag_io import vio_unavailable_reason
            vio_reason = vio_unavailable_reason(raw_bags, image_bag)
            if vio_reason:
                print(f'[!] VIO unavailable: {vio_reason}. Falling back to LIO (LiDAR + IMU).')
                a.lio = True
                image_bag = None
        if not a.lio and image_bag and Path(image_bag).is_file() and image_bag not in raw_bags:
            bags = list(raw_bags) + [image_bag]
        else:
            bags = raw_bags

        config = a.config
        if not config:
            if is_eagle and (resources() / "FAST-LIVO2/config/eagle.yaml").is_file():
                config = resources() / "FAST-LIVO2/config/eagle.yaml"
            else:
                config = resources() / "FAST-LIVO2/config/raven.yaml"

        camera = a.camera or (resources() / 'FAST-LIVO2/config/camera_raven.yaml')

        # Inject calib.json into FAST-LIVO2 and camera configs
        calib_file = getattr(a, 'calib_json', None)
        project_dir = Path(raw_bags[0]).parent if raw_bags else None
        config = prepare_fastlivo_config(
            config, a.output,
            project_dir=project_dir,
            calib_file=calib_file,
            camera_config=camera
        )
        if not a.camera and (a.output / "camera_raven.yaml").is_file():
            camera = a.output / "camera_raven.yaml"

        cmd=[str(engine()),'--input','-','--config',str(config),'--camera',str(camera),
             '--output',str(a.output),'--threads',str(a.threads)]
        if a.lio:cmd.append('--lio')
        opts = export_options(a)
        opts['lidar_topic'] = lidar_t
        opts['imu_topic'] = imu_t
        if not a.lio and not opts.get('image_topic'):
            opts['image_topic'] = '/camera_front/image_raw'
        from raven_app.subprocess_utils import hidden_window_options
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,**hidden_window_options()) as child:
            try:
                export_bags(bags,child.stdin,**opts)
                child.stdin.close()
                return child.wait()
            except (BrokenPipeError, OSError):
                try:child.stdin.close()
                except OSError:pass
                code = child.wait()
                if code != 0:
                    raise RuntimeError(f'FAST-LIVO2 SLAM failed with exit code {code}')
                return code
            except BaseException:
                try:child.stdin.close()
                except OSError:pass
                # EOF permits a normal flush; malformed input must not report success.
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.terminate();child.wait()
                raise
    if a.command=='refine-3dgs-poses':
        from raven_app.workflow import refine_colmap_3dgs_poses
        dataset = a.dataset.resolve()
        colmap = (a.colmap or dataset / 'colmap_3dgs').resolve()
        if not (colmap / 'sparse' / '0' / 'images.txt').is_file():
            raise FileNotFoundError(f'No COLMAP export at {colmap}')
        report = refine_colmap_3dgs_poses(
            colmap, (a.tracks or dataset / 'sparse' / '0').resolve(), update_export_report=True,
            prior_pos_m=a.prior_pos_cm / 100.0, prior_rot_deg=a.prior_rot_deg, max_error_px=a.max_error_px)
        print(json.dumps({key: report.get(key) for key in ('status', 'reason', 'before', 'after',
                                                         'pose_shift_cm', 'pose_rotation_deg') if key in report}, indent=2))
        return 0 if report['status'] in ('accepted', 'skipped') else 1
    if a.command=='calibrate':
        from raven_app.profile_manager import resolve_profile
        from raven_app.photometric_rig import refine_rig
        from raven_app.workflow import PHOTOMETRIC_RIG_FILE
        if a.rig_refine == 'none':
            raise ValueError('calibrate needs --rig-refine photometric or dt')
        dataset = a.dataset.resolve()
        reference = resolve_profile(a.profile)
        init = a.calib or reference
        dt = a.dt if a.dt is not None else json.loads(Path(init).read_text(encoding='utf-8')).get('dt_sync_seconds')
        if dt is None:
            for name in ('colmap_to_lidar_alignment.json', 'rig_calibration.json', 'calibracao_rigida_auto.json'):
                p = dataset / name
                if p.is_file():
                    try:
                        data = json.loads(p.read_text(encoding='utf-8'))
                        if 'dt_sync_seconds' in data and data['dt_sync_seconds'] is not None:
                            dt = float(data['dt_sync_seconds'])
                            print(f'[*] Initial time offset from {name}: {dt:+.4f} s')
                            break
                    except Exception:
                        pass
        if dt is None and a.coarse:
            dt = 0.0
            print(f'[*] No initial time offset: the coarse scan searches ±{a.coarse_dt_window:g} s around 0')
        if dt is None:
            raise ValueError('No initial time offset: pass --dt (SLAM reference, e.g. from the workflow log)')
        if a.masks_dir:
            from raven_app.person_masks import check_masks_match_frames
            check_masks_match_frames(a.masks_dir, dataset / 'images')
        from raven_app.third_camera import load_third_camera_configs, save_third_camera_config, ThirdCameraConfig
        from raven_app.workflow import _refinable_aux_camera
        aux_source = a.third_camera or (dataset / 'third_camera_calibrated.json')
        aux_all = load_third_camera_configs(aux_source) if Path(aux_source).is_file() else []
        aux_all = _profile_aux_cameras(aux_all, reference, dataset)
        result = refine_rig(dataset, init, float(dt), masks_dir=a.masks_dir, mode=a.rig_refine,
                            fix_dt=a.fix_dt, frames=a.frames, reference_profile=reference,
                            aux_cameras=[c for c in aux_all if _refinable_aux_camera(c)],
                            output=dataset / PHOTOMETRIC_RIG_FILE, coarse=a.coarse,
                            coarse_dt_window=a.coarse_dt_window)
        report = result.get('photometric_report', {})
        refined_aux = {d['camera_name']: ThirdCameraConfig.from_dict(d) for d in result.get('auxiliary_cameras', [])}
        if refined_aux:
            save_third_camera_config([refined_aux.get(c.camera_name, c) for c in aux_all],
                                     dataset / 'third_camera_calibrated.json')
        summary = {'calibration': str(dataset / PHOTOMETRIC_RIG_FILE),
                   'quality_status': result.get('quality_status'),
                   'rejection_reason': result.get('rejection_reason'),
                   'dt_sync_seconds': result.get('dt_sync_seconds'),
                   'holdout': report.get('holdout'),
                   'seconds': report.get('seconds'),
                   'auxiliary': {b['body']: {'quality_status': b['quality_status'], 'dt': b['dt'],
                                             'rejection_reason': b['rejection_reason'],
                                             'improvement': b['holdout']['improvement']}
                                 for b in report.get('bodies', []) if b['body'] != 'main'}}
        if a.save_profile:
            if result.get('quality_status') == 'accepted':
                from raven_app.profile_manager import save_profile_from_calibration
                holdout = report.get('holdout') or {}
                summary['saved_profile'] = str(save_profile_from_calibration(
                    result, a.save_profile, base_profile=str(reference) if reference else None,
                    validated_on={'dataset': str(dataset), 'date': time.strftime('%Y-%m-%d'),
                                  'holdout_cost_before': (holdout.get('initial') or {}).get('cost'),
                                  'holdout_cost_after': (holdout.get('refined') or {}).get('cost')}))
            else:
                summary['saved_profile'] = None
                print('[!] Profile not saved: the calibration was rejected')
        if a.report:
            Path(a.report).write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2))
        return 0 if result.get('quality_status') == 'accepted' else 3
    if a.command=='profile':
        return _profile_command(a)
    if a.command=='colorize':
        from scripts import pipeline_auto_calibrator_and_colorizer as pipeline
        if a.mask_persons:
            from raven_app.person_masks import read_mask_config
            read_mask_config(a.mask_config)
        from raven_app.slam_source import active_slam_dir
        dataset=a.dataset.resolve()
        active_slam = active_slam_dir(dataset)
        trj = pipeline.get_slam_trajectory_path(dataset)
        if not (active_slam/'pcd/all_raw_points.pcd').is_file() or not trj.is_file():
            raise FileNotFoundError(f'Missing dataset inputs: all_raw_points.pcd or SLAM trajectory ({trj.name})')
        is_equirect = not (dataset/'images'/'cam1').is_dir() or (dataset/'images'/'cam0'/'equirectangular.txt').is_file()
        check_cams = ('cam0',) if is_equirect else ('cam0', 'cam1')
        for cam in check_cams:
            if not any((dataset/'images'/cam).glob('*.jpg')):raise ValueError(f'Missing extracted frames in images/{cam}')
        if a.run_spirula and not pipeline.run_spirula_sfm_auto(dataset,matcher=getattr(a,'sfm_matcher',None)):raise RuntimeError('Spirula reconstruction failed')
        from raven_app.profile_manager import resolve_profile
        reference_profile = resolve_profile(a.profile)
        if a.masks_dir:
            from raven_app.person_masks import check_masks_match_frames
            check_masks_match_frames(a.masks_dir, dataset / 'images')
        if a.recalibrate_from_sfm:pipeline.recalibrate_from_sfm(dataset,fps=a.fps,reference_profile=reference_profile)
        masks_dir = a.masks_dir
        if a.mask_persons:
            from raven_app.person_masks import generate_person_masks, resolve_mask_config
            masks_dir = generate_person_masks(
                dataset, model_path=a.mask_model,
                threshold=a.mask_threshold, margin=a.mask_margin,
                mask_config=resolve_mask_config(a.mask_config, a.profile), backend=a.mask_backend
            )
        if a.remove_dynamic:
            from raven_app.dynamic_filter import run_dynamic_filter
            run_dynamic_filter(dataset)
        include_images = _resolve_cli_coverage_images(a, dataset, fps=a.fps, calib=a.calib)
        if a.method in ('sfm','all'):
            pipeline.colorize_via_spirula_sfm(
                dataset, fps=a.fps, use_vulkan=not a.no_vulkan,
                masks_dir=masks_dir, operator_radius=a.operator_radius,
                photometric=a.photometric, photometric_params=a.photometric_params,
                time_window=a.time_window, remove_dynamic=a.remove_dynamic,
                include_images=include_images
            )
        third_cfgs = None
        if getattr(a, 'third_camera', None):
            from raven_app.third_camera import load_third_camera_configs
            third_cfgs = load_third_camera_configs(a.third_camera)
        elif (dataset / 'third_camera_calibrated.json').is_file():
            from raven_app.third_camera import load_third_camera_configs
            third_cfgs = load_third_camera_configs(dataset / 'third_camera_calibrated.json')
        if a.method in ('direct','all'):
            from raven_app.workflow import resolve_calibration_file, _refine_rig_for_colorization
            calib = resolve_calibration_file(dataset, calib_json=a.calib, profile=a.profile)
            print(f'[*] Calibration: {calib}')
            dt = a.dt
            if a.rig_refine != 'none':
                dt_init = dt if dt is not None else json.loads(Path(calib).read_text(encoding='utf-8')).get('dt_sync_seconds')
                if dt_init is None:
                    print('[*] Rig refinement skipped: no time offset to start from (pass --dt)')
                else:
                    calib, dt, refined_aux = _refine_rig_for_colorization(
                        dataset, calib, float(dt_init), {}, mode=a.rig_refine,
                        init_calibration=a.calib or reference_profile, fix_dt=a.dt is not None,
                        masks_dir=masks_dir, reference_profile=reference_profile,
                        aux_cameras=third_cfgs or [])
                    if refined_aux:
                        by_name = {camera.camera_name: camera for camera in refined_aux}
                        third_cfgs = [by_name.get(camera.camera_name, camera) for camera in third_cfgs]
                        from raven_app.third_camera import save_third_camera_config
                        save_third_camera_config(third_cfgs, dataset / 'third_camera_calibrated.json')
            aligned = None
            if a.photo_alignment:
                from raven_app.photo_alignment import align_photos
                aligned = align_photos(dataset, calib, a.fps, dt, masks_dir)
            pipeline.colorize_via_direct_rigid(
                dataset, calib, fps=a.fps, dt_override=dt,
                use_vulkan=not a.no_vulkan, masks_dir=masks_dir,
                operator_radius=a.operator_radius,
                photometric=a.photometric, photometric_params=a.photometric_params,
                third_camera=third_cfgs, time_window=a.time_window,
                remove_dynamic=a.remove_dynamic, aligned=aligned,
                include_images=include_images
            )
        return 0
    if a.command=='workflow':
        from raven_app.workflow import execute_unified_workflow
        from raven_app.bag_io import detect_bag_topics
        lidar_t = a.lidar_topic
        imu_t = a.imu_topic
        preset = getattr(a, 'scanner', 'auto')
        if preset == 'eagle':
            if not lidar_t: lidar_t = '/livox/lidar'
            if not imu_t: imu_t = '/livox/imu'
        elif preset in ('raven', 'raven_max'):
            if not lidar_t: lidar_t = '/vanjee_722z'
            if not imu_t: imu_t = '/vanjee_imu_packets'
        elif (not lidar_t or not imu_t) and a.bag is not None and Path(a.bag).is_file():
            detected = detect_bag_topics([a.bag])
            if not lidar_t: lidar_t = detected['lidar_topic']
            if not imu_t: imu_t = detected['imu_topic']
        lidar_t = lidar_t or '/vanjee_722z'
        imu_t = imu_t or '/vanjee_imu_packets'

        calib_file = getattr(a, 'calib', None) or getattr(a, 'calib_json', None)
        dt_val = getattr(a, 'dt', None)
        return execute_unified_workflow(
            a.bag, a.insv, a.output,
            project_file=getattr(a, 'project_file', None),
            deliverables_out_dir=getattr(a, 'deliverables_dir', None),
            secondary_insv_path=getattr(a, 'secondary_insv', None),
            lio=a.lio,
            threads=a.threads,
            lidar_topic=lidar_t,
            imu_topic=imu_t,
            fps=a.fps,
            method=a.method,
            calib_json=calib_file,
            dt_override=dt_val,
            trim_start=getattr(a, 'trim_start', 0.0),
            trim_end=getattr(a, 'trim_end', 0.0),
            trim_end_at=getattr(a, 'trim_end_at', 0.0),
            trim_time_base=getattr(a, 'trim_time_base', 'lidar').replace('-', '_'),
            recalibrate=a.recalibrate,
            run_spirula=a.run_spirula,
            use_vulkan=not a.no_vulkan,
            export_ply=a.export_ply,
            export_pcd=a.export_pcd,
            export_colmap=a.export_colmap,
            colmap_export_dir=a.colmap_export_dir,
            seed_percent=a.seed_percent,
            process_gps=a.process_gps,
            gps_file=getattr(a, 'gps_file', None),
            gps_formats=a.gps_formats,
            geo_formats=a.geo_formats,
            mask_persons=a.mask_persons,
            masks_dir=a.masks_dir,
            mask_model=a.mask_model,
            mask_backend=a.mask_backend,
            mask_threshold=a.mask_threshold,
            mask_margin=a.mask_margin,
            mask_config=a.mask_config,
            operator_radius=a.operator_radius,
            photometric=a.photometric,
            photometric_params=a.photometric_params,
            third_camera=a.third_camera,
            image_bag_path=getattr(a, 'image_bag_path', None),
            use_image_bag=getattr(a, 'use_image_bag', False),
            revisit_refinement=getattr(a, 'revisit_refinement', False),
            rebuild=tuple(getattr(a, 'rebuild', ()) or ()),
            densify=getattr(a, 'densify', 'off'),
            densify_preset=getattr(a, 'densify_preset', 'balanced'),
            dense_quality=getattr(a, 'dense_quality', 'balanced'),
            dense_mesh=getattr(a, 'dense_mesh', None),
            optimize_glb=getattr(a, 'optimize_glb', False),
            keep_dense_work=getattr(a, 'keep_dense_work', False),
            photo_alignment=getattr(a, 'photo_alignment', True),
            slam_profile=getattr(a, 'slam_profile', 'timelapse'),
            slam_dir=getattr(a, 'slam_dir', None),
            profile=a.profile,
            scanner=preset,
            time_window=a.time_window,
            remove_dynamic=a.remove_dynamic,
            rig_refine=a.rig_refine,
            coverage_mode=getattr(a, 'coverage_mode', 'off'),
            coverage_scope=getattr(a, 'coverage_scope', 'all'),
            coverage_overlap=getattr(a, 'coverage_overlap', 65.0),
            coverage_views=getattr(a, 'coverage_views', 3),
            coverage_target=getattr(a, 'coverage_target', 95.0),
            coverage_every_n=getattr(a, 'coverage_every_n', 2),
            coverage_percent=getattr(a, 'coverage_percent', 50.0),
            coverage_max_images=getattr(a, 'coverage_max_images', None),
            coverage_min_distance=getattr(a, 'coverage_min_distance', None),
            coverage_selection=getattr(a, 'coverage_selection', None),
        )
    if a.command == 'dense':
        from raven_app.config import get_openmvs_bin
        from raven_app.openmvs_dense import densify_openmvs
        colmap_dir = a.colmap.resolve()
        include_images = None
        if getattr(a, 'camera_selection', None) is not None:
            from raven_app.camera_selector import load_camera_selection
            include_images = load_camera_selection(a.camera_selection)['selected_images']
        elif getattr(a, 'coverage_mode', 'off') != 'off':
            from raven_app.camera_selector import load_dataset_cameras, select_cameras
            views, cloud_xyz, _ = load_dataset_cameras(colmap_dir)
            if views:
                sel = select_cameras(
                    views,
                    mode=a.coverage_mode,
                    points_xyz=cloud_xyz,
                    overlap_threshold=a.coverage_overlap,
                    views_per_point=a.coverage_views,
                    every_n=a.coverage_every_n,
                    percentage=a.coverage_percent,
                )
                include_images = sel.selected_names
        report = densify_openmvs(colmap_dir, a.openmvs or get_openmvs_bin(), out_dir=a.output, quality=a.quality,
                                 mode=a.mode, use_lidar=not a.no_lidar, mesh=a.mesh,
                                 optimize_glb=getattr(a, 'optimize_glb', False),
                                 refine=not a.no_refine,
                                 run_dir=a.run, normals=False if a.no_normals else a.normals, keep_work=a.keep_work,
                                 reuse_dmaps=not a.no_reuse_dmaps, export_sky_masks=a.export_sky_masks,
                                 combine_sky_into_masks=a.combine_sky_masks,
                                 export_depths=a.export_depths, export_normals=a.export_normals,
                                 include_images=include_images)
        print(json.dumps(report, indent=2))
        return 0
    if a.command == 'photogrammetry-export':
        from raven_app.config import load_config
        from raven_app.photogrammetry_export import export_for, open_in
        folder = export_for(a.program, a.colmap.resolve(), out_dir=a.output)
        if a.open:
            open_in(a.program, folder, str(load_config().get(f'{a.program}_path', '') or ''))
        return 0
    if a.command == 'lichtfeld-export':
        from raven_app.lichtfeld_export import export_lichtfeld
        folder = export_lichtfeld(
            a.colmap.resolve(),
            out_dir=a.output.resolve() if a.output else None,
            max_points=a.max_points,
            voxel_size=a.voxel_size,
            include_visual_anchors=not a.no_visual_anchors,
            include_masks=not a.no_masks,
        )
        print(str(folder))
        return 0
    if a.command == 'lichtfeld-mcap-export':
        from raven_app.lichtfeld_mcap_export import export_lichtfeld_mcap
        folder = export_lichtfeld_mcap(
            a.project.resolve(),
            out_dir=a.output.resolve() if a.output else None,
            bag_path=a.bag.resolve() if a.bag else None,
            calib_path=a.calib.resolve() if a.calib else None,
            images_dir=a.images.resolve() if a.images else None,
            masks_dir=a.masks_dir.resolve() if a.masks_dir else None,
            insv_path=a.insv.resolve() if a.insv else None,
            secondary_insv_path=a.insv_secondary.resolve() if a.insv_secondary else None,
            fps=a.fps,
            sharp_window=a.sharp_window,
            include_masks=not a.no_masks,
            rotate_180=a.rotate_180,
            jpeg_quality=a.jpeg_quality,
            dt_sync=a.dt_sync,
            max_pairs=a.max_pairs,
        )
        print(str(folder))
        return 0
    if a.command == 'lichtfeld-apply-slam-calib':
        from raven_app.lichtfeld_mcap_export import update_calibration_from_lfs_slam
        written_path, summary = update_calibration_from_lfs_slam(
            a.slam_dir.resolve(),
            a.mcap_dir.resolve(),
            source_calib=a.calib.resolve() if a.calib else None,
            output_calib=a.output.resolve() if a.output else None,
            trajectory_path=a.trajectory.resolve() if a.trajectory else None,
            in_place=bool(a.in_place),
        )
        print(str(written_path))
        print(json.dumps(summary, indent=2))
        return 0
    if a.command == 'optimize-glb':
        from raven_app.glb_optimize import optimize_glb
        stats = optimize_glb(
            a.input.resolve(),
            a.output.resolve() if a.output else None,
            texture_quality=a.quality,
            max_texture_size=a.max_texture_size,
            draco=not a.no_draco,
        )
        print(json.dumps(stats, indent=2))
        return 0
    if a.command == 'mcp':
        from raven_app.mcp_server import LidarCameraMcpServer
        server = LidarCameraMcpServer()
        server.run_stdio()
        return 0
    if a.command == 'update':
        from raven_app.updater import check_for_updates, download_update, stage_windows_update, launch_staged_update
        repo = a.repo
        info = check_for_updates(repo=repo)
        if a.action == 'check':
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return 0 if info.get('status') == 'success' else 2
        elif a.action == 'download':
            if not info.get('has_update') and not repo:
                print(f"Already on latest version ({info.get('current_version')}).")
            dl_url = info.get('download_url')
            if not dl_url:
                print(json.dumps({'error': 'No download asset available for this release'}, indent=2))
                return 2
            out_target = a.output or (Path.cwd() / info.get('asset_name', 'update.zip'))
            def _progress(cur, total):
                pct = (cur / total * 100) if total > 0 else 0
                msg = chr(13) + f"[update] {pct:.1f}% ({cur}/{total} bytes)"
                sys.stdout.write(msg)
                sys.stdout.flush()
            print(f"Downloading from {dl_url} -> {out_target}...")
            download_update(dl_url, out_target, progress_callback=_progress)
            print(f"\nDownload completed: {out_target}")
            return 0
        elif a.action == 'install':
            dl_url = info.get('download_url')
            if not dl_url:
                print(json.dumps({'error': 'No download asset available to install'}, indent=2))
                return 2
            import tempfile
            pkg_path = a.output or (Path(tempfile.gettempdir()) / info.get('asset_name', 'update.zip'))
            if not pkg_path.is_file():
                print(f"Fetching release archive {info.get('asset_name')}...")
                download_update(dl_url, pkg_path)
            script = stage_windows_update(pkg_path, restart_app=not a.no_restart)
            launch_staged_update(script)
            print(f"Updater staged and launched ({script}). Exiting current process.")
            return 0
    if a.command in ('feedback', 'bug-report'):
        from raven_app.feedback import gather_diagnostics, build_github_issue_url, open_github_issue_in_browser, send_feedback_webhook, export_feedback_bundle
        report = {
            'title': a.title,
            'description': a.description,
            'category': a.category,
            'steps': a.steps,
            'contact': a.contact,
            'diagnostics': gather_diagnostics()
        }
        res: dict[str, object] = {'status': 'processed'}
        if a.browser:
            opened = open_github_issue_in_browser(report)
            res['browser_opened'] = opened
        else:
            res['issue_url'] = build_github_issue_url(report)
        webhook_res = send_feedback_webhook(report)
        res['webhook'] = webhook_res
        if a.export_bundle:
            bundle_path = export_feedback_bundle(report, a.export_bundle)
            res['bundle_path'] = str(bundle_path)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if a.command == 'trim':
        from raven_app.dataset_trim import trim_dataset_synchronized
        print(f"Trimming dataset: start={a.trim_start}s, end={a.trim_end}s")
        res = trim_dataset_synchronized(
            bag_path=a.bag,
            video_path=a.insv,
            output_dir=a.output,
            trim_start_sec=a.trim_start,
            trim_end_sec=a.trim_end,
            end_at_sec=a.trim_end_at,
            dt_sync=a.dt_sync,
            progress_callback=lambda stage, p: print(f"[{int(p*100):3d}%] {stage}"),
            secondary_video_path=a.secondary_insv,
            auxiliary_cameras=_cut_aux_cameras(a.third_camera),
            trim_time_base=getattr(a, 'trim_time_base', 'lidar').replace('-', '_'),
        )
        print(f"\nDataset trimmed successfully:")
        print(f"  Bag:   {res['bag_path']} ({res['bag_duration']:.2f}s, {res['bag_messages']} msgs)")
        print(f"  Video: {res['video_path']} ({res['video_duration']:.2f}s)")
        print(f"  Sync:  dt_sync = {res['dt_sync']:.4f}s")
        return 0
    if a.command == 'chunk':
        from raven_app.dataset_trim import split_dataset_into_chunks
        print(f"Dividing dataset into chunks: duration={a.chunk_duration}s, overlap={a.overlap}s")
        chunks = split_dataset_into_chunks(
            bag_path=a.bag,
            video_path=a.insv,
            output_dir=a.output,
            chunk_duration_sec=a.chunk_duration,
            overlap_sec=a.overlap,
            num_chunks=a.num_chunks,
            trim_start_sec=a.trim_start,
            trim_end_sec=a.trim_end,
            end_at_sec=a.trim_end_at,
            dt_sync=a.dt_sync,
            progress_callback=lambda stage, p: print(f"[{int(p*100):3d}%] {stage}"),
            secondary_video_path=a.secondary_insv,
            auxiliary_cameras=_cut_aux_cameras(a.third_camera),
            trim_time_base=getattr(a, 'trim_time_base', 'lidar').replace('-', '_'),
        )
        print(f"\nDivided dataset into {len(chunks)} overlapping chunks in {a.output}:")
        for c in chunks:
            print(f"  [{c['name']}] Bag: {c['bag_duration']:.1f}s | Video: {c['video_duration']:.1f}s | Overlap: {c['overlap_sec']:.1f}s")
        return 0
    raise ValueError('Unknown command')


def _resolve_cli_coverage_images(a, dataset: Path, *, fps: float = 2.0, calib=None):
    """Resolve selected image subset for `colorize` when --coverage-mode is active."""
    mode = getattr(a, 'coverage_mode', 'off')
    if mode == 'off':
        return None
    from raven_app.camera_selector import (
        SELECTION_FILE,
        load_camera_selection,
        load_dataset_cameras,
        save_camera_selection,
        select_cameras,
    )
    if mode == 'manual':
        sel_path = a.coverage_selection or (dataset / SELECTION_FILE)
        return load_camera_selection(sel_path)['selected_images']
    views, cloud_xyz, _ = load_dataset_cameras(
        dataset, fps=fps, dt_sync=getattr(a, 'dt', None), calib_path=calib,
        prefer_sfm=(getattr(a, 'method', 'direct') in ('sfm', 'all')),
    )
    if not views:
        raise ValueError(f'No posed camera views found in {dataset} for coverage selection')
    res = select_cameras(
        views,
        mode=mode,
        points_xyz=cloud_xyz,
        overlap_threshold=a.coverage_overlap,
        views_per_point=a.coverage_views,
        target_coverage_pct=a.coverage_target,
        every_n=a.coverage_every_n,
        percentage=a.coverage_percent,
        max_images=a.coverage_max_images,
        min_distance_m=a.coverage_min_distance,
        time_window=(a.time_window if getattr(a, 'time_window', None) and a.time_window > 0 else None),
    )
    save_camera_selection(dataset / SELECTION_FILE, res)
    return res.selected_names


def _cut_aux_cameras(path):
    """Auxiliary cameras as configured (not INSV-expanded), for trim and chunk."""
    if not path:
        return None
    from raven_app.third_camera import ThirdCameraConfig
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    cameras = data['cameras'] if isinstance(data, dict) and 'cameras' in data else (data if isinstance(data, list) else [data])
    return [ThirdCameraConfig.from_dict(camera) for camera in cameras]


def _profile_aux_cameras(configs, reference, dataset):
    """Auxiliary cameras for calibrate: the given configs, completed from the profile, plus
    profile cameras whose frames the dataset has."""
    from raven_app.rig_profile import apply_profile_to_aux_cameras, load_profile
    try:
        rig = load_profile(reference) if reference else None
    except (OSError, ValueError):
        return list(configs)
    configs = apply_profile_to_aux_cameras(configs, rig)
    names = {c.camera_name for c in configs}
    for camera in (rig.auxiliary_camera_configs() if rig else []):
        if camera.camera_name not in names and (Path(dataset) / 'images' / camera.camera_name).is_dir():
            configs.append(camera)
    return configs


def _profile_command(a):
    from raven_app import profile_manager as pm
    from raven_app.rig_profile import load_profile, save_profile, slugify, validate_profile
    command = a.profile_command
    if command == 'list':
        print(json.dumps(pm.list_available_profiles(), indent=2))
        return 0
    if command == 'cameras':
        from raven_app.rig_bootstrap import CAPTURE_ADVICE, MOUNT_ORIENTATIONS, catalogue_choices
        print(json.dumps({'cameras': catalogue_choices(),
                          'orientations': {k: v['label'] for k, v in MOUNT_ORIENTATIONS.items()},
                          'capture_advice': CAPTURE_ADVICE}, indent=2, ensure_ascii=False))
        return 0
    if command == 'show':
        print(json.dumps(load_profile(pm.resolve_profile(a.profile)).to_dict(), indent=2))
        return 0
    if command == 'validate':
        try:
            data = json.loads(Path(a.file).read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            print(json.dumps({'valid': False, 'errors': [str(exc)]}, indent=2))
            return 3
        errors = validate_profile(data)
        print(json.dumps({'valid': not errors, 'errors': errors}, indent=2))
        return 0 if not errors else 3
    if command == 'import':
        profile = load_profile(a.file)
        if a.name:
            profile.name, profile.profile_id = a.name, slugify(a.name)
        profile.is_default = False
        print(save_profile(profile, pm.get_user_profiles_dir() / f'{slugify(profile.profile_id)}.json'))
        return 0
    if command == 'export':
        profile = load_profile(pm.resolve_profile(a.profile))
        Path(a.file).write_text(json.dumps(profile.to_dict(), indent=2), encoding='utf-8')
        print(a.file)
        return 0
    if command == 'create':
        data = json.loads(Path(a.from_calibration).read_text(encoding='utf-8'))
        if data.get('quality_status') == 'rejected':
            raise ValueError(f'{a.from_calibration} was rejected: {data.get("rejection_reason")}')
        print(pm.save_profile_from_calibration(data, a.name, base_profile=a.base))
        return 0
    if command == 'new':
        from raven_app.rig_bootstrap import build_profile
        profile = build_profile(a.name, camera=a.camera, scanner_preset=a.scanner, scanner_model=a.scanner_model,
                                offset_cm=tuple(a.offset_cm), orientation=a.orientation,
                                extra_rpy_deg=tuple(a.rpy), width=a.width, height=a.height)
        path = save_profile(profile, pm.get_user_profiles_dir() / f'{profile.profile_id}.json')
        if a.set_default:
            pm.set_default_profile(str(path))
        print(path)
        print(f'[*] Next: process a capture with --profile {profile.profile_id} --rig-refine none, then run '
              f'calibrate --dataset <output> --profile {profile.profile_id} --coarse --save-profile "{a.name}"')
        return 0
    if command == 'set-default':
        print(pm.set_default_profile(a.profile))
        return 0
    raise ValueError(f'Unknown profile command {command}')


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        return run(parse(argv))
    except KeyboardInterrupt:
        print('Cancelled.', file=sys.stderr)
        return 130
    except Exception as e:
        if os.environ.get('LC360_DEBUG', '').strip().lower() in ('1', 'true', 'yes'):
            import traceback
            traceback.print_exc()
        # Some errors (MemoryError, bare AssertionError) carry no message: name the type.
        print(f'RavenCalibrator: {str(e) or type(e).__name__}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
