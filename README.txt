Retouch Studio 0.8 — локальная ретушь кожи для Windows 10/11 x64

Запуск
  1. Распакуйте весь ZIP целиком в одну папку. Все runtime DLL, включая libmediapipe.dll, должны лежать рядом с RetouchStudio.exe; не переносите EXE отдельно.
  2. Запустите RetouchStudio.exe. Интерфейс использует Direct3D 12 с синхронизацией
     кадров; если он недоступен при запуске, программа переключается на OpenGL.
     Активный режим указан в заголовке. Для принудительного OpenGL запустите
     RetouchStudio-OpenGL.cmd из распакованного архива.
  3. Если появляется сообщение об ONNX Runtime, установите Microsoft Visual C++ Redistributable x64:
     https://aka.ms/vc14/vc_redist.x64.exe

Работа с фотографиями
  • Перетащите файлы в окно или нажмите «Открыть». Маленький × в углу миниатюры
    убирает фото из очереди, оставляя исходный файл на диске.
  • Большие кадры сразу вписываются в окно. После изменения масштаба нажмите
    «Вписать», чтобы снова увидеть весь кадр. «Оригинал» на верхней панели
    переключает вид до/после. EXIF-ориентация учитывается при загрузке.
  • Поддерживаются JPEG, PNG и TIFF до 64 Мп. NEF/RAW сначала переведите в TIFF
    или JPEG. Программа экспортирует RGB 8 бит, без исходных EXIF и ICC-профиля.
    Для предсказуемой работы с цветом подготовьте исходник в sRGB.
  • «Сохранить» экспортирует JPEG, PNG или TIFF в размере исходника с учётом
    ориентации. Выбирайте PNG/TIFF, чтобы избежать повторного JPEG-сжатия.
    «Пакетный JPEG» сохраняет очередь в выбранную папку (*_retouched.jpg).
    Оригиналы и уже существующие файлы не перезаписываются.
  • Поддерживаются одиночные портреты и групповые фотографии: одновременно
    обрабатывается до 12 лиц. На кадрах высокого разрешения (в том числе
    24–45 Мп) SCRFD ищет лица по перекрывающимся фрагментам 1024×1024, а не
    уменьшает весь оригинал до одного превью. BiSeNet + MediaPipe уточняет до 478
    ориентиров на найденном лице. Для каждого лица строится своя защитная
    область; маски объединяются, а семантический фильтр отдельно защищает
    волосы, бороды, одежду и фон. Если лицо не найдено, ретушь не применяется:
    это предотвращает случайное попадание маски на фон. Обработка выполняется локально.

Что изменилось в 0.8
  • В ZIP включены только необходимые runtime-компоненты: SCRFD (`models/scrfd_2.5g.onnx`), MediaPipe Face Landmarker (`models/face_landmarker.task`), `libmediapipe.dll` и ONNX Runtime DLL. Основные веса Heal и семантической защиты встроены в EXE.
  • Неиспользуемые legacy ONNX-модели, экспериментальный `skin_signals.onnx` и обучающие PyTorch checkpoint-файлы (`*.pt`) не распространяются. Внешний Glowlytics acne detector также не входит в ZIP: он остаётся отдельной экспериментальной опцией и подключается вручную по инструкции ниже.

Что изменилось в 0.7
  • Ретушь крупных планов и профиля. Раньше при отсутствии лица кадр не
    трогали вовсе — а именно на таких кадрах (крупный план, профиль) пятен
    больше всего. На 9 кадрах из пар «до/после» полнота выросла с 0,37 до 0,52,
    точность — с 0,40 до 0,46; на пяти кадрах без найденного лица изменено
    0 пикселей вне маски кожи.
  • Взвешенная оценка внешних моделей. Проверены три: Glowlytics acne_detector
    (YOLOv8s, MIT), Glowlytics skin_signals и aoguai/skin-retouching-onnxruntime.
    Подробности и замеры — в AUDIT_RU.md. Итог: acne_detector на ваших кадрах
    заметно слабее встроенного детектора (AUC 0,58 против 0,93), поэтому он
    оставлен как выключенная экспериментальная возможность; skin_signals.onnx
    нерабочий (нет внешних весов), у aoguai не указана лицензия.
  • Перепроверена модель детектора пятен на 39 парах (32 старые + 7 новых).
    Ни одна схема дообучения не обошла веса 0.6.2, поэтому они оставлены;
    альтернативный набор (обучен на всех парах) лежит в исходниках.
  • Добавлены headless-тесты интерфейса: окно теперь проверяется без дисплея.

  Внешний детектор акне (по желанию)
    Модель не входит в дистрибутив. Чтобы включить её:
      1. Скачайте acne_detector.onnx (Glowlytics, MIT, 44,7 МБ) и положите
         в папку models рядом с RetouchStudio.exe:
         https://huggingface.co/mufasabrownie/glowlytics-skin-models
         SHA-256: de7b25f3d1e2af69ee18f2b55cb6d93edf3c8dd29662a1c64cf8d903c3fa8526
      2. В окне появится флажок «Второй детектор пятен (Glowlytics, эксперимент)».
         По умолчанию он выключен.
    В CLI то же самое — переменной окружения RETOUCH_ACNE=1,
    путь к модели — RETOUCH_ACNE_MODEL.

Что изменилось в 0.6.2 Preview
  • Обновлены встроенные веса детектора Heal. Из 22 выровненных пар «до/после»
    17 использованы для дообучения, пять — только для проверки. Подмешивание
    весов выбрано по четырём разбиениям обучающей группы, не по этим пяти кадрам.
  • На пяти отложенных кадрах ROC AUC: 0,901 → 0,915; AP: 0,106 → 0,109.
  • Алгоритм восстановления кожи не менялся. Фото и внешние веса не входят
    в дистрибутив; новые встроенные коэффициенты не требуют загрузки моделей.

Исправление интерфейса из 0.6.1 Preview
  • На Windows отрисовка больше не зависит от OpenGL, если доступен Direct3D 12.
  • Подсказки не перескакивают с кнопки на кнопку вслед за курсором: каждая
    появляется только после паузы.

Что изменилось в Heal 0.6 Preview
  • Исправлены повороты защитной маски вокруг глаз и рта и маски лица.
    На тестовом портрете эффект теперь захватывает пропущенный прыщ на подбородке,
    не затрагивая центральную часть губ. Это не гарантия для всех портретов.
  • Тон оценивается по окружающей коже с учётом локального освещения. Переход
    шире и мягче, мелкая текстура берётся из исходника. По умолчанию один проход.
  • Остаточная краснота возможна; алгоритм не гарантирует различение родинок,
    веснушек и прыщей. Перед экспортом проверяйте результат в масштабе 100 %.

Экспериментальная защита MediaPipe
  • По умолчанию выключена. Включите «Защита волос,
    одежды и фона (эксперимент)» в отдельной строке под панелью инструментов.
    Переключатель влияет на предпросмотр, сохранение и пакетную обработку.
  • Модель работает локально, отдельно на каждом найденном лице. Она только
    сужает маску Heal, а ориентиры MediaPipe продолжают защищать глаза, брови и рот.
    Если защита не сработает из-за ошибки модели, ретушь не выполняется.
  • В CLI для включения используйте RETOUCH_MEDIAPIPE=1.

Детектор лица
  Текущая схема: SCRFD 2.5G + MediaPipe Face Landmarker, с поддержкой
  групповых снимков и поиска небольших лиц на перекрывающихся фрагментах.

Сборка из исходников
  Windows (Rust stable и GNU linker из MinGW-w64 в PATH) или Linux + MinGW-w64:
    rustup target add x86_64-pc-windows-gnu
    cargo build --locked --release --target x86_64-pc-windows-gnu --bin retouch
  Положите Windows x64 DLL из Microsoft.ML.OnnxRuntime 1.23.2 рядом с EXE.
  Для упаковки на Linux: sh tools/package.sh /полный/путь/к/output
  Тесты ядра на Linux: cargo test --locked --no-default-features --target x86_64-unknown-linux-gnu
  Тесты интерфейса (без дисплея):
    cargo test --locked --no-default-features --features gui --target x86_64-unknown-linux-gnu --bin retouch
  Воспроизведение калибровки: tools/calibrate_pairs07.py (нужны исходные пары),
    tools/exp_models.py (сравнение схем обучения на кэше признаков),
    tools/train_release.py (финальные веса), tools/eval_glowlytics.py и
    tools/sweep_glowlytics.py (оценка внешних моделей).
    ONNX Runtime для Linux: задайте ORT_DYLIB_PATH.

Код: MIT OR Apache-2.0. Лицензии ONNX Runtime и MediaPipe входят в ZIP.

Автоматическая сборка Windows x64 (MSVC)
  При установленном Rust stable и Visual Studio C++ Build Tools выполните
  в PowerShell из корня проекта:
    .\tools\build_windows.ps1 -OutputDirectory dist
  Скрипт запускает тесты ядра, собирает GUI и CLI, добавляет ONNX Runtime DLL
  и создаёт ZIP в dist. Также доступна сборка через GitHub Actions:
  .github/workflows/windows-build.yml (автоматически при push в рабочую ветку и при PR в main).
  Техническая оценка внешних моделей aoguai и ограничения их подключения:
  AOGUAI_INTEGRATION_RU.md.


Разглаживание кожи
-------------------
Отдельный ползунок «Разглаживание кожи · чувствительность» управляет мягким edge-preserving фильтром внутри маски BiSeNet. Нулевое значение отключает разглаживание. Маска SCRFD/BiSeNet и зоны защиты глаз, бровей и губ ограничивают область воздействия. Интенсивность Heal остаётся независимой.


ONNX model paths (optional overrides)
-------------------------------------
By default, the Windows build loads models from the ./models directory next to the executable.
For custom locations, set RETOUCH_SCRFD_MODEL to the SCRFD ONNX file path and/or
RETOUCH_BISENET_MODEL to the BiSeNet ONNX file path before launching the application.
The application validates file presence and ONNX session/model compatibility during initialization.
The BiSeNet skin mask uses CelebAMask-HQ classes 1 (skin), 10 (nose), and 14 (neck);
feature exclusions for eyes, eyebrows and mouth remain applied by the existing pipeline.


Experimental defect-size tuning (advanced)
------------------------------------------
The calibrated Heal detector keeps its release defaults. For controlled tests,
the connected-component limits can be overridden before launch:
  HEAL_MIN_AREA       minimum component area in pixels (default 3)
  HEAL_MAX_AREA       maximum component area in pixels (default: scale-derived)
  HEAL_MAX_DIAMETER   maximum component bounding-box diameter (default: scale-derived)
Values are clamped to safe bounds; maximum area is never lower than minimum area.
These are diagnostic environment overrides, not recommended everyday presets.
The optional Glowlytics YOLO source remains disabled by default because evaluation
on the project's 39 paired images showed substantially lower AP than the calibrated
native detector. Native Heal remains the primary detector and repair method.


Size-aware native defect repair
-------------------------------
The experimental precision branch now assigns conservative repair profiles by
connected-component diameter. Tiny spots use a tighter context radius and retain
more high-frequency texture; medium spots use the calibrated default profile;
larger accepted spots use a wider lighting context and softer feather.
All sizes still use the existing native local-lighting reconstruction. This is
not yet Telea or MI-GAN, and no unverified model weights or new runtime
dependencies are included. The stable branch is unchanged.


Windows GUI renderer
--------------------
The Windows GUI is built with eframe's OpenGL (Glow) renderer only.
The Direct3D 12 / wgpu backend is not compiled into the GUI build.
This does not change CPU image processing, SCRFD, BiSeNet, Heal or smoothing.
For OpenGL stability, use a current graphics driver with OpenGL support.

SCRFD close-up retry
--------------------
When the full-frame SCRFD pass finds no face on an image up to 1024 px,
the detector retries overlapping 90% crops. This is a scale/coverage fallback;
the SCRFD model, score threshold and landmark geometry filters are unchanged.
