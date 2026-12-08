# Сборка RetouchStudio для Windows x64

## Локальная сборка

1. Установите Rust stable через rustup и Visual Studio 2022 Build Tools с workload
   **Desktop development with C++**.
2. Откройте PowerShell в корне распакованного проекта.
3. Выполните:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\tools\build_windows.ps1 -OutputDirectory dist
   ```

Скрипт добавляет target `x86_64-pc-windows-msvc`, запускает unit-тесты ядра,
собирает GUI и CLI в release, скачивает ONNX Runtime 1.23.2 из NuGet,
кладёт две требуемые DLL и лицензии рядом с приложением и создаёт ZIP.

## Сборка через GitHub Actions

В архив добавлен `.github/workflows/windows-build.yml`. После загрузки исходников
в GitHub Actions можно запустить workflow вручную через **Actions → Windows x64
release → Run workflow**. ZIP появится в разделе Artifacts завершённого запуска.

## Важные ограничения текущей поставки

- Этот build kit содержит исходники и автоматизацию сборки, но не содержит
  скомпилированный EXE.
- В среде, где подготовлен архив, отсутствуют `cargo` и `rustc`; поэтому здесь
  нельзя подтвердить успешную компиляцию или запуск Windows-бинарника.
- Модели aoguai не включены. Смотри `AOGUAI_INTEGRATION_RU.md`.
