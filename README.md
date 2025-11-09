# Next Word Prediction on Shakespeare's *Hamlet*

This project packages an LSTM language model trained on Shakespeare's *Hamlet* and a Streamlit UI that predicts the most likely next word given a short input phrase. It also includes a small utility for converting legacy `.h5` model weights into the modern `.keras` format.

## Project Structure

- `lstmRNN/app.py` — primary Streamlit app that loads `next_word_lstm2.keras`.
- `lstmRNN/app1.py` — alternate Streamlit app targeting an earlier saved model.
- `lstmRNN/converting_model.py` — helper script for converting `.h5` models to `.keras`.
- `lstmRNN/experiment.ipynb` — end-to-end training notebook covering data prep and model experiments.
- `lstmRNN/hamlet.txt` — training corpus used to fit the tokenizer and LSTM.
- `lstmRNN/next_word_lstm*.keras` — pre-trained LSTM checkpoints.
- `lstmRNN/tokenizer.pkl` — serialized Keras tokenizer aligned with the models.

## Quick Start

1. **Create an isolated environment (recommended):**
   - Using `venv`:
     ```bash
     python -m venv .venv
     .venv\Scripts\activate  # Windows
     source .venv/bin/activate  # macOS/Linux
     ```
   - Using `conda`:
     ```bash
     conda create -n hamlet-lstm python=3.10
     conda activate hamlet-lstm
     ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   If a `requirements.txt` file is not present, install the essential packages directly:
   ```bash
   pip install streamlit tensorflow numpy
   ```

3. **Launch the Streamlit app:**
   ```bash
   cd lstmRNN
   streamlit run app.py
   ```

4. **Use the UI:**
   - Enter a short phrase in the text input (default: “To be or not to”).
   - Click **Predict** to display the model’s suggested next word.

## Model Conversion Utility

For legacy `.h5` models that carry `batch_shape` metadata incompatible with current TensorFlow, run:

```bash
cd lstmRNN
python converting_model.py
```

This script rebuilds the model configuration without legacy fields and writes a cleaned checkpoint (`next_word_lstm_fixed.keras`).

## LSTM Model Variants

- `next_word_lstm.keras` — baseline model with the original training parameters.
- `next_word_lstm1.keras` — variant tuned with a different hidden size to balance accuracy and speed.
- `next_word_lstm2.keras` — latest model used by `app.py`, trained with extended epochs and dropout for better generalization.

Each model aligns with the shared `tokenizer.pkl`. Swap the `load_model` path in `app.py` or `app1.py` to experiment with the variants.

## Training Notebook

`lstmRNN/experiment.ipynb` reproduces the full training workflow:

- Downloads the Hamlet corpus from NLTK (`nltk.corpus.gutenberg`), writes it to `hamlet.txt`, and lowercases the text.
- Builds a `Tokenizer`, constructs n-gram training sequences, pads them to a uniform `max_sequence_len`, and splits into train/test sets.
- Trains multiple Sequential models with `Embedding → LSTM → Dropout → LSTM → Dense` stacks under different hyperparameters:
  - **Model A (`next_word_lstm2.keras`)**: embedding size 200, stacked LSTMs with 256 units, dropout 0.3, `Adam` lr `1e-4`, up to 50 epochs with early stopping.
  - **Model B (`next_word_lstm1.keras`)**: embedding size 100, LSTM sizes 150/100, dropout 0.2, `Adam` lr `5e-4`, 50 epochs with early stopping.
  - **Model C (`next_word_lstm.keras`)**: earlier baseline with similar architecture but fewer training epochs (8) for faster experimentation.
- Saves the trained checkpoint in `.keras` format alongside the tokenizer for use in the Streamlit apps.

## Notes

- The tokenizer and model checkpoints must stay together; retraining or swapping models requires regenerating `tokenizer.pkl`.
- If you retrain the model, ensure the input sequence length in the app matches the new model’s expected context (`model.input_shape[1] + 1`).
- Streamlit automatically reloads when you modify `app.py`, making it easy to iterate on the interface.

Enjoy experimenting with next-word prediction on classic literature!


