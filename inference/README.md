# inference: model A on the PC

The trained model is a GGUF file (`model-a.q8_0.gguf`, about 1.6 GB for the 1.5B model). It runs on
the CPU of an i5 12th gen; no GPU needed. Nothing is sent over the network.

Pick one way to run it:

```bash
# a) in-process (simplest)
pip install llama-cpp-python
export PCBAI_MODEL=$PWD/build/model-a/model-a.q8_0.gguf

# b) llama.cpp server (https://github.com/ggml-org/llama.cpp releases)
llama-server -m build/model-a/model-a.q8_0.gguf -c 4096 --port 8080
export PCBAI_MODEL=http://127.0.0.1:8080

# c) Ollama
cd build/model-a && ollama create pcbai-a -f Modelfile
export PCBAI_MODEL=ollama:pcbai-a
```

Then:

```bash
# datasheet -> footprint + STEP + symbol, with model A as a second reader of the drawing and pins
python -m pcbai part datasheet.pdf --name MY_PART            # uses $PCBAI_MODEL when set
python -m pcbai part datasheet.pdf --name MY_PART --model ollama:pcbai-a

# score it on the held-out real pages (same metric as the notebook's eval.json)
python -m tests.eval_model_a --limit 50
```

In the review table, values from the model show `model` as their source (confidence 0.6); rule
values the model agrees with get confidence 0.9; disagreements are listed in the notes. Every
value is still confirmed by you before anything is generated.

Speed on an i5-1235U class CPU (8 threads): a drawing page is about 2,000 tokens in and 100 out,
so expect roughly 10-30 s per page for the 1.5B q8_0 model; pin tables with many pins take longer.
