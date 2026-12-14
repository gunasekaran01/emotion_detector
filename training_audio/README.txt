TRAINING AUDIO FOLDER
=====================

Put each recording inside the folder that matches its emotion:

  normal-conv/        normal conversation
  normal-happy/       happy speech
  abnormal-angry/     angry
  abnormal-fear/      fear / distress
  abnormal-disgust/   disgust
  abnormal-sad/       sad
  abnormal-surprise/  surprise

Rules for good results
----------------------
- Formats: .wav (best), .mp3, .flac, .ogg, .m4a
- Tamil speech, clear voice, roughly 2-10 seconds per clip
- Aim for 100+ clips per class (50 is the bare minimum, 30 triggers a warning)
- Keep classes roughly balanced
- Use MANY different speakers. If the same speaker appears in every class,
  the model learns the voice instead of the emotion.
- Do not put the same recording in two folders, and do not copy the audio/
  test samples here if you want an honest test score.
- Folder names must match the class names exactly.

Then run from the project folder:

  python train.py --augment
