# Разработка RetouchStudio в GitHub Codespaces

Codespaces поднимает Linux-контейнер с Rust, зависимостями GUI и удалённым рабочим столом XFCE. Окно RetouchStudio показывается в браузере через noVNC. Windows EXE для повседневных правок не собирается.

## Первый запуск

1. Откройте репозиторий на GitHub и переключитесь на ветку `feature/scrfd-mediapipe-landmarker`.
2. Нажмите **Code → Codespaces → Create codespace on feature/scrfd-mediapipe-landmarker**.
3. При первом создании контейнера скрипт `.devcontainer/setup-runtime.sh` загрузит Linux-библиотеки ONNX Runtime и MediaPipe, а также модели SCRFD и Face Landmarker. Файлы моделей и runtime сохраняются в `.devcontainer/runtime` и `target`, они исключены из Git.
4. После запуска Codespace откройте forwarded port **6080**. Он открывает удалённый рабочий стол noVNC в браузере.
5. В терминале Codespaces запустите:

   ```bash
   bash .devcontainer/run-retouch.sh
   ```

6. Для проверки фотографии загрузите её в папку `test-data/` через Explorer Codespaces и перетащите файл в окно приложения. Папка `test-data/` исключена из Git: личные фотографии не попадут в коммиты случайно.

В текущем Linux-профиле запускается GUI без системного диалога выбора файлов. Для теста используйте drag-and-drop. Это не меняет Windows-версию приложения.

## Ежедневный цикл

- Редактируйте код в Codespaces (VS Code в браузере или локальный VS Code, подключённый к Codespace).
- Быстрые проверки локально:

  ```bash
  cargo fmt --all -- --check
  cargo test --locked --no-default-features --lib
  cargo test --locked --no-default-features --features gui --bin retouch
  ```

- При push/PR workflow **Linux fast checks** проверяет форматирование, ядро и headless GUI-тесты.
- Сборка Windows x64 запускается вручную: **Actions → Windows x64 checkpoint build → Run workflow**. Также она запускается при push тега `retouch-v*`.
- Перед слиянием в `main` отдельно проверяем Windows ZIP и реальные фотографии на Windows.

## Важные ограничения

- Codespaces запускает Linux-сборку, а не Windows EXE. Это быстрый способ проверять интерфейс и алгоритмические изменения, но не замена финальному Windows checkpoint.
- В Codespaces используется программный рендеринг OpenGL через Mesa. Скорость интерфейса и обработки может отличаться от Windows.
- SCRFD и MediaPipe загружаются в окружение Codespaces отдельно; в Git не добавляются.
- Не помещайте личные фотографии в отслеживаемые Git-файлы. Используйте только `test-data/`, которая игнорируется Git.
- Доступность и стоимость Codespaces зависят от лимитов GitHub-аккаунта и организации.
