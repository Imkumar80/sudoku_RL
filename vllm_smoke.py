
from vllm import LLM, SamplingParams


def main():
    model = "Qwen/Qwen3-1.7B"

    llm = LLM(
        model=model,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.70,
        max_num_seqs=1,
        enforce_eager=True,
    )

    outputs = llm.generate(
        ["Solve this Sudoku conceptually. What is 2 + 2?"],
        SamplingParams(temperature=0.0, max_tokens=64),
    )

    for output in outputs:
        print("Generated:", output.outputs[0].text)


if __name__ == "__main__":
    main()
