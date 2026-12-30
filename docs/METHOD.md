# Method

The code follows the order of this page: [signals.py](../src/duobeat/signals.py), [model.py](../src/duobeat/model.py), [inference.py](../src/duobeat/inference.py), [train.py](../src/duobeat/train.py).

## Input

Every 2 s the network receives the last 8 s of the PPG and of the three accelerometer axes, and the last 16 s for its spectra. All signals are resampled to 32 Hz and pass a causal high-pass filter at 0.4 Hz, which removes slow drift and gravity.

- **PPG**: scaled to zero mean and unit variance in each window, clipped at five standard deviations.
- **Movement**: the three axes are divided by their common RMS value. The logarithm of the RMS value is added as a fourth channel, so the encoder still knows how strong the movement was.

## Encoders

| Layer | Output |
|---|---|
| Convolution, 15 samples, stride 2, 64 channels | 128 steps |
| Convolution, 7 steps, stride 2, 128 channels | 64 steps of 1/8 s |
| Two BiLSTM layers, 32 units per direction | 64 steps of 64 values |
| Mean over time, two fully connected layers | summary of 256 values |

Both encoders have these layers and separate weights. The BiLSTM layers read the window backwards as well. The window is already complete at that point, so this needs no future data.

## Context

The summaries of the current window and of the 30 windows before it pass four causal convolutions (kernel size 3, dilations 1, 2, 4, 8). The result is the context vector. It steers the scoring, shapes the tracker, and has a small vote of its own.

## Evidence for every candidate heart rate

For each of the 191 candidates from 30 to 220 BPM the decoder computes

- the amplitude of the PPG and of the movement at half, one, two and three times the candidate rate, from Hann windows of 8 and 16 s,
- the coherence between PPG and movement at the rate and its double, from 13 overlapping segments of 4 s, and the amplitude that is left in the PPG without the coherent part.

The frequencies lie exactly on the candidates, so nothing is interpolated. The movement enters as the root of the sum of squares over the axes, which does not depend on how the watch sits on the wrist.

## Scoring

Three small stacks of convolutions along the HR axis, one per source, and four residual blocks turn the evidence into one score per candidate. The same weights slide over all candidates. In every block the context scales and shifts the channels (FiLM). The scores and the vote of the context are added.

## Tracker

A Bayes filter carries the belief from one window to the next. It first spreads the belief with a learned curve over changes of up to 25 BPM, whose width and drift depend on the context, and then multiplies it with the evidence of the new window. A small learned probability allows a jump to any HR, so the tracker can leave a wrong value.

## Heart rate and confidence

The reported HR is the median of the final distribution, which minimizes the expected absolute error. The raw confidence `c` is the probability within 5 BPM of it. The calibrated confidence is

```
confidence = sigmoid(a + b * logit(c))
```

The two numbers `a` and `b` are fitted on validation people and stored with the network. They never change the HR. The thresholds 0.5 and 0.8 were chosen before the test. The results use 0.8.

## Training

| | |
|---|---|
| Examples | sequences of 32 windows (70 s), 32 per step, 8000 steps |
| Target | Gaussian with a standard deviation of 1.5 BPM around the ECG heart rate |
| Loss | cross entropy of the final belief, plus 0.3 times the same for the evidence before the tracker and for each of the two votes |
| Optimizer | AdamW, peak learning rate 0.001, warm-up over 5% of the steps, cosine decay, weight decay 0.02, gradient clipping at 1 |
| Weights | exponential moving average with a factor of 0.998. The average after the last step is kept |
| Augmentation | playback up to 1.4 times faster or slower (the HR changes with it), random rotation of the accelerometer, movement added to the PPG in 30% of the sequences |

All settings are in `RECIPE` in [train.py](../src/duobeat/train.py) and `DEFAULT` in [model.py](../src/duobeat/model.py).
