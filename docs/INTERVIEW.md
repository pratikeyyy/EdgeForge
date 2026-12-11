# Engineering questions and answers

## Why does the smallest model sometimes run slower?

For small matrices, converting inputs, applying quantization scales and dispatching additional operators can cost more time than the arithmetic saves. Compare the measured latencies for each precision on the same hardware. Attributing a delay to a particular operation would require a profiler.

## What keeps the test set out of selection?

The [selector](../edgeforge/policy.py) reads only validation accuracy, size and p95. A [unit test](../tests/test_policy.py) removes the test scores entirely and checks that the result is unchanged. Revising the design after reviewing test scores would still require a fresh holdout.

## Why use a new process for every model?

A previous session can leave allocations behind. Separate workers reduce that effect. The process RSS still includes Python, data and runtime overhead. The memory sampler can miss a short spike.

## How can I verify the exported model?

The trainer checks floating-point logits against PyTorch. The [replay script](../examples/predict.py) checks the chosen file hash and reruns test predictions with ONNX Runtime. The main run should produce 349 correct predictions out of 360 using the recorded environment.

## What does Pareto frontier mean in Model inspector?

A model belongs to this group if no other model matches or improves all three measures while strictly improving at least one. A model that is larger but much faster can belong alongside a smaller, slower one.

## What would make this research stronger?

Two of five runs exceeded the one-point loss allowance on held-out examples despite passing the validation check. The [study](STUDY.md) proposes testing a more conservative rule with uncertainty bounds on unseen writers and multiple devices. No GPU speedup or publication is claimed.
