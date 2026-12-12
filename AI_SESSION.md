# AI session record
I worked with an AI assistant in short checkpoints and ran every
command on his own laptop. Checks made before accepting code: read the SHL PDF;
inspected the zip and found no transcripts, half-point labels and unlabeled
test data; used file to find MP4 and mixed sample rates; decoded one MP4 and
one 8 kHz WAV, then all 100 clips; compared wav2vec CTC and Whisper
tiny/base/small on 5.0 and 1.0 clips and chose base.en; tested one real model
batch and parameter counts; caught and fixed a Python 3.14 DataLoader pickle
error by making collate a top-level class; verified four non-overlapping
parameter groups summed to all trainable parameters; ran 3 CPU epochs;
reproduced validation metrics in test.py and asserted original order and
1-5 prediction bounds. Suggested code from another source was rejected where
it imported train.py into test.py, used a private wav2vec API, or could
overwrite the best checkpoint with a worse final epoch.


Gemini chat link: https://share.gemini.google/t5z69ArHmYn7
Muse chat file: https://drive.google.com/file/d/1-pvUVNHm54qS99KqbK480PlIb3qP-ml1/view?usp=sharing
