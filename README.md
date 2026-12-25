# L0-Bench · Where does a model lose the thread?

A language model can arrive at the right answer after making an incorrect intermediate update. L0-Bench makes the intermediate states observable. It asks a model to trace a small Python program, then checks each step against the execution recorded by Python.

This is a study fork of [Simeng Sun and colleagues’ implementation](https://github.com/SimengSun/L0-reasoning-bench). The [paper](https://arxiv.org/abs/2503.22832) and the baseline results below belong to the original authors.

## What a score means

Suppose a reference trace has ten lines. A response matches the first six, diverges on line seven and recovers on line eight. The scorer counts **six correct steps** and marks the whole trace as failed. That distinction separates models that make early errors from those that stay on track until the last few steps.

```mermaid
flowchart TD
    A["Grammar and input limits"] --> B["Generate a Python program and inputs"]
    B --> C["Record reference traces"]
    C --> D["Sample by length and add demonstrations"]
    D --> E["Build a prompt for each input"]
    E --> F["Collect model traces"]
    C --> G["Compare the matching prefix"]
    F --> G
    G --> H["Summarize accuracy, voting and pass at k"]
```

The [trace analyzer](src/evaluators/aggregator.py) looks for the `L2,` marker and compares updates in order. For a conditional step ending in a comma, it checks the line number. Majority voting selects the most frequent cleaned response. Pass@k estimates the chance of at least one fully correct attempt among *k* samples.

## Inspect a run

1. **Choose the data.** The [Git LFS archive](example_data/L0_bench.tar.gz) contains 80,000 records in `data.jsonl`, 2,500 in `fewshots.jsonl` and evaluation indices for splits 1, 3, 5 and 7. If your checkout contains only a pointer, retrieve the LFS object before extracting it. Use trusted data because the evaluator loads serialized Python indices.
2. **Check the prompt.** The [default template](src/evaluators/prompts/default.txt) combines the program, worked examples and a new input. The [evaluator](src/evaluators/evaluator.py) removes the initial and final state snapshots from the target, leaving the individual operations to predict.
3. **Read the outputs.** Each voter writes a `logs.jsonl` file under its own results directory. The [aggregator](src/evaluators/aggregator.py) groups responses by example ID and writes `res_eval.summary`. Compare runs with the same split, prompt, example count and sampling settings.

## Generate a new benchmark

The upstream environment uses Python 3.12.3 and the `simengs/l0-bench:v0.1` Docker image. See the [container recipe](dockerfiles/Dockerfile.vllm) and [dependency snapshot](dockerfiles/requirements_v0.1.txt). Several wheel paths are specific to that environment.

Start with [the smaller configuration](src/generators/configs/example_easy.yaml). Set a writable `output_path` and choose a process count suitable for the machine. The [generator](src/generators/generator.py) runs three stages in order.

| Stage | What it produces |
| --- | --- |
| Generate | [Grammar rules](src/generators/grammar.py) define programs. The [tracer](src/generators/tracer.py) executes them and records input and trace pairs in `data.jsonl`. |
| Sample | Trace lengths determine the evaluation bins and their `index_*.bin` files. |
| Augment | Further inputs for the same programs supply demonstrations in `fewshots.jsonl`. |

Run this from the repository root in the configured environment.

```sh
python src/generators/generator.py src/generators/configs/example_easy.yaml
```

The smaller example allows up to 100 trace steps and 32 augmented inputs per program. The [larger example](src/generators/configs/example.yaml) raises those limits to 500 and 64. Both permit custom grammars through `overwritten_grammar` and `overwritten_terminal`.

## Evaluate a model

In [run_eval.yaml](src/evaluators/configs/run_eval.yaml), point `data.folder` to the directory containing the generated files, set `eval.root_folder` to the absolute path of `src`, and choose a writable `eval.result_folder`. Select an available split, keep the few-shot pool within the available examples, and set the model path and hardware options.

To inspect prompts without inference, set `model.model_name_or_path` to `"none"` and call the evaluator directly. Tokenizer setup may still need network access. From the project root, run the following in a subshell.

```sh
(
  cd src/evaluators
  PYTHONPATH=.. python evaluator.py --config_file configs/run_eval.yaml --voter_id 0
)
```

For a full run, use a fresh results directory, configure the actual model, then invoke [the launcher](src/evaluators/launcher.py) from the root. Local mode starts a vLLM server and background client processes. Slurm mode schedules jobs. Choose voting sizes no larger than the number of completed voters.

```sh
python src/evaluators/launcher.py --config_file src/evaluators/configs/run_eval.yaml
```

<details>
<summary>Baseline results reported by the upstream authors</summary>

| **Model Name** | Thinking mode on | Steps to Err. ↑ (Single Attempt) | Steps to Err. ↑ (majvote @ 31) | Trace Acc. (%) (Single Attempt) | Trace Acc. (%) (majvote @ 31) | Trace Acc. (%) (pass @ 31) |
|----------------|------------------|--------------------|--------------------|----------------------|----------------------|--------------------|
| **Closed-source models** | | | | | | |
| o1                          | Y | 122.2 | -   | 92.0 | -   | -   |
| claude-3-7-sonnet           | Y | 118.6 | -   | 95.1 | -   | -   |
| claude-3-7-sonnet           | N | 114.0 | -   | 86.1 | -   | -   |
| gpt-4o-2024-11-20           | N | 112.5 | -   | 76.4 | -   | -   |
| claude-3-5-sonnet-20241022  | N | 108.5 | -   | 83.3 | -   | -   |
| o3-mini (high)                    | Y | 92.8  | -   | 60.6 | -   | -   |
| **Open-weight models**      |   |       |     |      |     |     |
| QwQ-32B                     | Y | 120.0 | 124.9 | 86.6 | 96.1 | 99.8 |
| Deepseek-R1                 | Y | 115.7 | 121.4 | 91.5 | 97.4 | 97.9 |
| DeepSeek-R1-Distill-Qwen-32B  | Y | 114.4 | 123.4 | 80.4 | 94.9 | 99.8 |
| DeepSeek-R1-Distill-Llama-70B | Y | 104.4 | 116.3 | 62.0 | 79.6 | 96.6 |
| DeepSeek-R1-Distill-Qwen-14B  | Y | 99.3  | 118.3 | 56.8 | 83.5 | 97.8 |
| Meta-Llama-3.1-405B-Instruct  | N | 99.1  | 106.2 | 63.0 | 73.1 | 93.2 |
| Qwen2.5-72B-Instruct          | N | 94.3  | 102.6 | 55.2 | 66.9 | 89.9 |
| Qwen2.5-32B-Instruct          | N | 88.3  | 101.8 | 50.4 | 66.0 | 90.0 |
| Meta-Llama-3.1-70B-Instruct   | N | 82.8  | 93.9  | 42.4 | 54.7 | 85.9 |
| Qwen2.5-Coder-32B-Instruct    | N | 81.4  | 92.4  | 44.0 | 56.8 | 84.4 |
| Qwen2.5-14B-Instruct          | N | 60.9  | 73.4  | 23.7 | 35.7 | 73.7 |
| Qwen2.5-Coder-7B-Instruct     | N | 52.3  | 68.4  | 17.1 | 32.4 | 62.5 |
| Qwen2.5-7B-Instruct           | N | 41.2  | 54.2  | 11.3 | 22.8 | 44.1 |
| Meta-Llama-3.1-8B-Instruct    | N | 33.2  | 40.7  | 6.5  | 11.5 | 33.9 |
| DeepSeek-R1-Distill-Qwen-7B | Y | 8.7   | 11.7  | 3.8  | 11.2 | 28.8 |

</details>

## License and citation

[Apache License 2.0](LICENSE). Please cite the original work when using L0-Bench.

```bibtex
@article{sun2025l0reasoningbenchevaluatingprocedural,
      title={L0-Reasoning {B}ench: Evaluating Procedural Correctness in Language Models via Simple Program Execution},
      author={Simeng Sun and Cheng-Ping Hsieh and Faisal Ladhak and Erik Arakelyan and Santiago Akle Serano and Boris Ginsburg},
      year={2025},
      journal={arXiv:2503.22832},
}
```
