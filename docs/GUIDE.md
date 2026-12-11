# Why would you compress a working model?

Imagine an offline handwriting reader. You have 10 KiB for the file that reads a digit. Your trained network takes almost 199 KiB. Buying more storage might be impossible, and shrinking the network can introduce mistakes. How do you choose what to ship?

EdgeForge runs that comparison. The digit reader is one example model. You can also [import a classifier](../README.md#bring-a-model) trained elsewhere.

## Try three decisions in the demo

Download [the standalone dashboard](../runs/digits/index.html) and open the file in a browser. If you are viewing its source on GitHub, use **Download raw file**. The graphs, examples and model files are embedded.

| Change one setting | What happens in the recorded run | Why |
|---|---|---|
| Set **Size limit** to 10 KiB | Compact INT8 is selected | The file is 7.29 KiB and validation accuracy clears the threshold. |
| Lower the limit to 5 KiB | No match | Every candidate exceeds the storage budget. |
| Reset and choose **Lowest p95** | Pruned 50% FP32 is selected | It took 7.07 µs or less for 95% of measured calls, the best result among eligible models. |

Reset again and select **Error explorer**. Six previously correct predictions became mistakes, while one old mistake was fixed. The compact model therefore recognized five fewer digits out of 360. Select **Model inspector** to see the operators that ran, the memory used by the process and the file hash.

## From pixels to a decision

A digit is an 8 by 8 image. Read its 64 brightness values in row order, then divide by 16 to get values between zero and one. The neural network returns ten scores. The index of the largest score is the predicted digit.

The training split has 1,078 labeled examples. The validation split has 359 examples for choosing among models. The test split holds 360 examples for checking the outcome. These splits answer different questions. Training learns the weights. Validation chooses a candidate. Testing measures how that choice generalizes.

### What are the alternatives?

- **Baseline** is the large reference network. The two hidden layers have 256 and 128 units.
- **Pruning** removes entire units with small estimated contributions, deletes their incoming and outgoing weights, then trains the remaining network for another 16 epochs.
- **Compact** learns from the labels using just 48 and 24 hidden units.
- **Distilled** starts with the same weights as Compact. It also learns the teacher’s distribution of scores. For example, the teacher might think a particular 8 resembles a 3. The student can learn from that uncertainty.
- **Quantization** represents weights with fewer bits. INT8 uses eight bits per integer, compared with 32 bits per FP32 number. Scale factors and extra operators take space, so the entire file may shrink by less than four times or even grow.

The 27.3× size ratio in the main example combines a change in architecture and a change in precision. To isolate quantization, compare Compact FP32 with Compact INT8.

### How is the winner chosen?

With a baseline validation accuracy of 97.21% and a loss allowance of one percentage point, the minimum is about 96.21%. The program checks unrounded values, applies storage and latency limits, then ranks the survivors according to your goal. The test scores do not enter the formula.

**File size** measures disk storage. **RSS** estimates how much host memory the entire running process occupies. **Latency** measures the time for one prediction. These numbers can move in different directions. The demo replays a CPU benchmark. To measure a different machine, [run the benchmark there](../README.md#reproduce-locally).

## What can you take away?

Download ONNX saves the current recommendation. ONNX is a format for exchanging trained models between tools. Run [the prediction example](../examples/predict.py) to check the supplied model against the test set. Export CSV saves a comparison table. The [experiment note](STUDY.md) explains how the decision changed across five runs.
