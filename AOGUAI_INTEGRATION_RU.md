# Интеграция aoguai/skin-retouching-onnxruntime в RetouchStudio

## Вывод по текущему исходному коду

Полный перенос Python-пайплайна в RetouchStudio нельзя считать готовым только
после добавления ONNX-файлов: в проекте aoguai есть отдельные preprocessing,
ROI, patch aggregation, blend-layer composition и postprocessing. Их контракт
должен быть воспроизведён в Rust до подключения модели к GUI/CLI.

В исходниках RetouchStudio уже есть ONNX Runtime (`ort = 2.0.0-rc.12`), YuNet,
MediaPipe Selfie Multiclass и локальная защита `face::exclusion_mask_for_image`.
В `pipeline::Prepared` строится `exclusion`, а `heal::heal_pass` проверяет её
при выборе кандидатов, компонентов и пикселей коррекции.

Важно: текущий `heal.rs` не использует донорские патчи. Он оценивает локальную
плоскость освещения по кольцу чистой кожи и корректирует низкочастотную
составляющую, сохраняя исходную мелкую текстуру. Поэтому интеграция
`local_inpainting.onnx` — это отдельный новый backend, а не простая замена
функции выбора донорского патча.

## Что именно даёт upstream

Согласно `docs/ONNX_DEPLOYMENT_REPORT.md` upstream-проекта:

| Файл | Назначение | Входной контракт |
|---|---|---|
| `model.onnx` | маска кожи / whitening; не полная модель ретуши | RGB HWC float32, длинная сторона 800 |
| `retouch_generator.onnx` | основная сеть сглаживания | `1×3×512×512`, RGB, диапазон `[-1, 1]` |
| `local_detection.onnx` | локальный поиск дефектов | `1×3×768×768`, RGB, диапазон `[-1, 1]` |
| `local_inpainting.onnx` | восстановление локальных дефектов | image patch + mask patch; точные формы брать из экспортированной модели |
| `face_detector.onnx` | RetinaFace, raw loc/conf/landms | `1×3×H×W`, float32 |

Отчёт указывает, что `retouch_generator.onnx`, `local_detection.onnx`,
`local_inpainting.onnx` и `face_detector.onnx` экспортируются из checkpoint-файлов.
`model.onnx` сам по себе не является полной моделью ретуши.

## Почему модели не добавлены в этот дистрибутив

В пользовательском архиве RetouchStudio присутствуют только `yunet.onnx` и
`selfie_multiclass.onnx`. Моделей aoguai там нет. Для трёх новых сетей требуются
экспортированные ONNX-артефакты и проверка их фактических входов/выходов.
Нельзя подменять их фиктивными файлами или подключать по предположительным
тензорным именам.

Перед распространением весов необходимо отдельно проверить лицензию каждого
upstream checkpoint и право перераспространения экспортированных весов.
Документация aoguai прямо отделяет лицензию адаптационного кода от лицензий
моделей и pretrained weights. Upstream notes указывают Apache-2.0 для карточки
основной ModelScope skin-retouching модели и MIT для карточки RetinaFace, но это
не является автоматическим разрешением распространять любые файлы из форка.

## Безопасный план интеграции

1. Получить и проверить ONNX-файлы, включая `onnx.checker`, имена и формы
   входов/выходов, opset и размер файлов.
2. Сначала реализовать отдельный опциональный `retouch_generator` backend.
   Его выход смешивать с оригиналом только через `skin × (1 - exclusion)`.
3. Затем реализовать локальный detection/inpainting backend за feature flag.
   Любой компонент, пересекающий exclusion, отклонять целиком; маску передавать
   в inpainting и повторно применять при финальном compositing.
4. Сравнить результаты на контрольных портретах: губы, брови, ресницы, волосы,
   веснушки, родинки, прыщи, профиль и крупный план.
5. Оставить текущий `heal.rs` как fallback и переключать backend только после
   успешной загрузки и валидации модели.

## Проверка сборки

Для Windows x64 добавлен `tools/build_windows.ps1` и workflow
`.github/workflows/windows-build.yml`. Workflow выполняет unit-тесты, собирает
GUI и CLI под MSVC, добавляет ONNX Runtime DLL и публикует ZIP как GitHub Actions
artifact. В текущей среде Rust toolchain отсутствует, поэтому сборка здесь не
запускалась и готовый EXE не подтверждён.
