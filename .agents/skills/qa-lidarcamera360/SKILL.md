---
name: qa-lidarcamera360
description: "QA completo de release para o LidarCamera360 (desktop PyQt6 + 32 comandos CLI headless + visualizador 3D + i18n EN/PT-BR + temas claro/escuro + automação CUA desktop). Inspirado em bruno-lang/qa-de-produto e expandido para cobertura exaustiva de produto. Use antes de lançar qualquer versão, após alterações de UI/CLI ou quando o usuário pedir para testar o app inteiro como humano e com evidência em print."
---

# QA de Produto — LidarCamera360

Regra de ouro: **nenhuma versão sai sem teste headless + matriz de UI com prints + navegação humana real (CUA) + inspeção visual dos prints + reteste após cada correção.**
"Deve funcionar" não vale. Print inspecionado e suíte verde valem.

## Quando rodar

- Antes de lançar qualquer versão (ex.: v0.5.0, v0.5.1, v0.6.0).
- Depois de adicionar ou modificar views, diálogos, comandos CLI, perfis de rig ou traduções.
- Depois de cada correção de bug: retestar o cenário exato **e** os caminhos ao redor (regressão).
- Quando o usuário relatar qualquer problema: reproduzir, corrigir, retestar com print e adicionar à lista de regressão abaixo.

## As 3 Camadas Obrigatórias

### Camada 1 — Headless / Código (`run_all_tests.py` + Matriz CLI + Auditoria i18n)
```powershell
python tools/run_all_tests.py
pytest tests/test_qa_headless_matrix.py -v
python tests/smoke_packaged.py --exe dist/LidarCamera360/LidarCamera360.exe
```
Cobre:
- Todos os testes unitários e de integração existentes.
- Todos os 32 subcomandos CLI (`--help`, `--version`, `--headless` sem comando → código 2).
- Entradas inválidas e maliciosas (`--fps nan`, `--fps -1`, caminhos inexistentes, scanner inválido, coverage mode inválido).
- Smoke tests funcionais (`doctor` JSON, `profile list/show/validate`, `extract-gps` válido e sem fix `no_valid_gps`, `gui --smoke-test`, `.lc360` `clean --dry-run` / `compact --inspect` / validação de arquivo corrompido).
- Auditoria estática de i18n: todas as chamadas `tr("...")` vs `locales/pt-BR.json` e compatibilidade de placeholders `{...}`.

### Camada 2 — Matriz Exaustiva de GUI + Auditoria de Layout + Prints
```powershell
python tools/qa_gui_runner.py --out artifacts/qa_v050/screenshots
$env:QT_QPA_PLATFORM="offscreen"; pytest tests/test_qa_gui_exhaustive.py -v
```
- **Configuração isolada**: nunca alterar settings nem projetos recentes reais do usuário.
- **Telas obrigatórias**:
  - 7 views principais: `UnifiedWorkflowView`, `SlamView`, `ColorizeView`, `InspectView`, `CalibrationView`, `DoctorView`, `SettingsView`.
  - `UnifiedWorkflowView` rolado (topo, meio, base) + troca de presets de scanner (`raven`, `raven_max`, `eagle`, etc.) + toggles opcionais (Masking, Dense Photogrammetry, Textured Mesh, Georeferencing, Trim/Chunk, Coverage mode, LichtFeld/RealityScan/Metashape, GPS/RTK).
  - Barra de menus (5 menus: File/Arquivo, Project/Projeto, View/Exibir, Tools/Ferramentas, Help/Ajuda).
  - Diálogos e janelas: `_NewProjectDialog`, `AddSourceDialog`, `MaskSettingsDialog`, `CameraSelectionDialog`, `ExportViewDialog`, `FeedbackDialog`, `NewRigDialog`, `PointCloudViewerWindow` (com `.ply` sintético e painéis Clipping/Edit/Georeference).
- **Matriz obrigatória**:
  - `dark` + `en` @ `1440×900` (todas as views + scroll + todos os diálogos + viewer 3D)
  - `light` + `en` @ `1440×900` (todas as views + diálogos principais)
  - `dark` + `pt-BR` @ `1440×900` (todas as views + diálogos principais)
  - `dark` + `pt-BR` @ `960×660` (tamanho mínimo da janela — caça corte/sobreposição)
- **Auditoria programática de geometria**: zero widgets visíveis com `width <= 0` ou `height <= 0`, zero truncamento severo de texto, zero sobreposição inesperada.

### Camada 3 — Navegação Humana Real via `cua-driver`
- Abrir o app real (`python lidarcamera360.py`) com ambiente limpo.
- Navegar como humano pela barra lateral, menus superiores, Settings (troca de tema e idioma), Unified Studio (clique em Iniciar vazio), Visualizador 3D (`Ctrl+3`) e diálogos (fechar com `Esc`).
- Salvar prints reais do desktop em `artifacts/qa_<versao>/cua_screenshots/`.
- Encerrar o app e a sessão CUA sem deixar processos órfãos.

## As 3 Personas de Teste

1. **Operador em campo (apressado)**: lê só título, preset de scanner e botão principal. Quer abrir pasta, selecionar scanner (`raven` / `raven_max`), rodar e exportar. Se um botão engana ou exige adivinhar jargão, é bug de UX.
2. **Usuário novo (leigo em SLAM/SfM)**: abre sem contexto e sem projeto salvo. Em 5 segundos precisa entender o que é cada aba, o que está faltando preencher e qual é o próximo passo claro em português/inglês.
3. **Usuário destrutivo (maldade leve de propósito)**:
   - Clica em Iniciar / Colorizar / Exportar com campos vazios ou espaços.
   - Cola caminhos inexistentes, inválidos ou com caracteres especiais.
   - Abre `.lc360` corrompido ou truncado.
   - Clica duas vezes rápido no mesmo botão.
   - Troca tema (Dark/Light) e idioma (EN/PT-BR) com o visualizador 3D aberto.
   - Redimensiona para `960×660` em PT-BR (textos mais longos).
   - Aperta `Esc` em modais e fecha janelas no meio.
   - Nada pode travar, crashar com access violation, duplicar ação ou perder dados.

## Auditoria Visual dos Prints (Checklist)

Inspecione **todos** os prints gerados com leitura visual:
- [ ] Contraste legível em Dark **e** Light (nada de cinza-no-cinza ou branco-no-branco).
- [ ] Zero texto cortado, espremido ou sobreposto em `960×660` e `1440×900`.
- [ ] Tradução PT-BR completa e natural (sem misturar inglês sem necessidade nem texto de bastidor).
- [ ] Estados vazios e erros dizem o que aconteceu e qual o próximo passo (sem traceback cru).
- [ ] Menus, botões, abas e checkboxes refletem corretamente o estado ativo.
- [ ] Visualizador 3D abre limpo, painéis visíveis e legíveis, fecha sem crash.
- [ ] Sem processos órfãos ou configurações do usuário poluídas após o QA.

## Regressão — Bugs que já morderam

Mantenha esta lista atualizada a cada ciclo de QA. Cada bug real descoberto entra aqui:

- [ ] `ruff check raven_app --select F821,F822,F823`: zero nomes indefinidos (ex.: `NameError: os` em `unified_workflow_view._open_deliverables_dir()` ao clicar em abrir pasta de entregas com `.lc360` aberto, causando `0xc0000409` no Qt6Core).
- [ ] Com um projeto `.lc360` aberto, testar clique em `btn_open_deliverables`, `Project > Open Project Location` e `Project > Open Deliverables Folder`.
- [ ] `theme_manager.py`: nunca usar `QApplication.setStyleSheet(...)` global em runtime no Windows (causa access violation `0xC0000005` com `qfluentwidgets` / troca de tema com visualizador 3D aberto). Usar `QApplication.setPalette(...)`.
- [ ] `tests/conftest.py`: manter `QT_QPA_PLATFORM=offscreen`, `_SESSION_QAPP` vivo e patch de `styleSheetManager.register` (evita `widget.destroyed.connect` causar access violation `0xC0000005` durante GC no Windows).
- [ ] `tests/test_timelapse_trim.py`: sempre guardar referência da `QApplication` (`_app = ...`) para não causar abort `0xC0000409`.
- [ ] `tests/test_v050_fixes.py`: asserção de passes OpenMVS (`draft`) deve refletir `DENSIFY_PRESETS['draft'] = (6, 1)` (`pass 2/2`).
- [ ] `cli.py`: `inspect-bag` deve falhar com código não-zero quando o arquivo `.bag` não existe (não retornar JSON vazio com exit 0).
- [ ] `cli.py`: não imprimir `Traceback` cru no stderr em erros esperados do usuário (habilitar apenas com `LC360_DEBUG=1`).
- [ ] `_NewProjectDialog` (`gui.py`): usar `BodyLabel` + `PrimaryPushButton`/`PushButton` do Fluent (não `QFormLayout` cru nem `QDialogButtonBox` nativo, que ficavam ilegíveis no modo escuro).
- [ ] `viewer_window.py`: spinbox `Point Size` precisa de largura mínima >= 160px para não cortar `2,00`.
- [ ] `unified_workflow_view.py`: `aux_input` precisa de `setMinimumWidth(270)` e `dense_layout` precisa ser `FlowLayout()` para não cortar textos em PT-BR a `960×660`.
- [ ] `locales/pt-BR.json`: manter cobertura >= 98% e todos os placeholders `{...}` compatíveis.
- [ ] `CHANGELOG.md`: verificar bullets duplicados nas notas de release.
- [ ] Troca de tema/idioma com `PointCloudViewerWindow` aberto ou logo após fechá-lo não pode crashar.
- [ ] `SmoothScrollArea` em views de scroll não pode preencher fundo sólido opaco (`autoFillBackground` falso).
- [ ] `georeference` não pode gravar EXIF GPS em fotos quando o norte verdadeiro não está resolvido.
- [ ] `--headless` sem subcomando deve sair com código 2 sem abrir GUI.

## Portão de Entrega & Relatório de QA

Entregar sempre um relatório curto em markdown (`qa_<versao>_report.md`) com:
1. **Veredito**: pronto para lançar / bloqueado, e por quê em 1 frase.
2. **Bloqueantes** (impede uso, crash ou perda de dado): o quê, onde, print, correção.
3. **Importantes** (atrapalha UX, tradução ou layout): idem.
4. **Menores** (acabamento): lista rápida.
5. **O que foi testado**: pytest + matriz CLI + matriz GUI (telas × temas × idiomas × tamanhos) + walkthrough CUA + cobertura de prints.
6. **Regressão**: status de cada item da lista acima.
7. **O que não foi testado e por quê**: nunca fingir cobertura (ex.: scan real multi-GB GPU, RealityScan/Metashape externos, instalador PyInstaller não compilado).
