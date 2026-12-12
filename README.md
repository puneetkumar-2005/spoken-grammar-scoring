# Spoken Grammar Scoring

CPU PyTorch pipeline for the SHL assignment. Frozen wav2vec 2.0
(facebook/wav2vec2-base-960h) and BERT (bert-base-uncased), learnable
softmax-weighted sums over all 13 hidden states, d=128, one 4-head Transformer
encoder layer with key padding mask and masked attention pooling, packed
bidirectional GRU with masked mean/max pooling, text-to-audio cross-modal
attention with residual and LayerNorm, per-dimension three-way gated fusion
(softmax across audio/text/cross), and an MLP head. Predictions are kept in
1 to 5 with 1 + 4 * sigmoid(z).

Loss is 0.5 L1 + 0.5 MSE by default, both command-line arguments: MSE matches
RMSE, L1 is robust to half-point rating outliers. AdamW has four
non-overlapping groups, asserted to cover every trainable parameter once:
sequence layers at 1e-4, layer scalars/gate/head at 1e-3, weight decay 0.01
except biases, LayerNorm parameters and layer-weight scalars. Linear warmup
then cosine decay, stepped once per optimizer step. Pearson and RMSE are
computed over the whole validation set.

## Dataset checks and necessary deviations
The supplied zip had 68 train and 32 test clips, no transcripts, half-point
train labels, no test labels, and .wav names covering 25 MP4 files plus WAV at
8/16/22.05/44.1/48 kHz, mono and stereo. Files are decoded from disk on each
request with ffmpeg to mono 16 kHz, truncated to --max_audio_sec (20 s).
Transcripts are generated once and cached. wav2vec CTC and Whisper
tiny/base/small were compared on 5.0 and 1.0 clips; whisper-base.en was
clearest without removing low-score grammar errors. Train-only augmentation is
random gain up to +/-6 dB then Gaussian noise at 15-30 dB SNR; no per-clip
amplitude normalisation, which would undo gain. Workers are seeded from
torch.initial_seed(), so num_workers=2 streams differ and a fixed seed repeats.

Place the supplied dataset at data/dataset. Dataset and pretrained models are
not included in this public repository.

## Run
pip install -r requirements.txt
python train.py --epochs 3 --batch_size 4 --max_audio_sec 20 --num_workers 2
python test.py --num_workers 2

## Verified CPU result
54 train, 14 validation, 203,853,952 frozen and 733,468 trainable parameters.
Groups: 565,376 / 3,585 / 163,968 / 539 parameters.
Epoch 1: total 0.6115, L1 0.5934, MSE 0.6297, grad norm 2.8138, Pearson 0.1466, RMSE 0.9122.
Epoch 3: total 0.5277, L1 0.5330, MSE 0.5224, grad norm 3.5415, Pearson 0.3096, RMSE 0.8952.
test.py reproduced Pearson 0.3096 and RMSE 0.8952, then wrote 32 test rows in
original test.csv order. true_score is blank because test.csv has no labels.
Predictions are narrow (2.7789-3.0003), expected with 54 training clips and
3 epochs; this is a working mock pipeline, not a claim of strong accuracy.

## AI use
AI assistance was used live, one verified step at a time. The exported session
record is in AI_SESSION.md.
