## Comparison to other DL profiling tools

DLProf only profiles the latency of each layer without providing FLOPs and memory access amounts. DPro supports measuring memory access amount with OP fusion optimization. But it only supports training frameworks (e.g., Tensorflow) and can't provide FLOPs and memory access amount of the fused OP within the inference runtime. We will provide a table to compare the existing profiling tools in our final paper.

## Error handling of layer mapping

In a few cases, the backend workflow may fail to exactly match the backend layer to the original layer. For one or more sequential unmatched backend layers, we leverage *effort fusion* with constraints on data dependencies of the corresponding unmatched subgraphs and treat them as the approximation of the actual operator fusion, which is proved to be accurate enough in Section 4.3.


## TensorRT model conversion overheads

With DNNRoof, TensorRT model conversion takes up most of the profiling time (90.6% on average within Table 3). The detailed evaluation breakdowns of standard model conversion and end-to-end inference time are listed below.

| model | Model convert time (s) | Analytical model Prof. time (s) | NCU Prof. time (s)|
| --- | --- | --- | ---|
|efficientnetv2_rw_s fp16|388|401|1141|
|efficientnetv2_rw_s fp32|173|191|1949|
|mobilenetv2_100 fp16|182|194|664|
|mobilenetv2_100 fp32|130|147|448|
|resnet50 fp16|138|150|379|
|resnet50 fp32|67|84|338|
|mixer_b16_224 fp16|335|354|1098|
|mixer_b16_224 fp32|151|170|895|


## Model inference performance optimization case study with DNNRoof
ShuffleNet V2 is a lightweight CNN network with state-of-the-art in terms of speed and accuracy tradeoff, but using DNNRoof we discovered there is still some room for the increase of speed without the drop of accuracy on some particular hardware. 

On Nvidia A100 (A100-PCIE-40G, TensorRT, fp16, batch size 128), with the DNNRoof's end-to-end profiling, we noticed the ShuffleNet V2 x1.0 model only reached 11.847 TFLOPS, while the runtime's roof tested by DNNRoof and the theoretical announced by the vendor is 276.168 TFLOPS and 312 TFLOPS.

With DNNRoof, we found the main reason for the inefficiency is the Shuffle operation itself, then we optimized Shuffle Net V2 by replacing some Shuffle operations with a full-sized Conv pipeline, which reached a 21.41% interference latency speedup (2.4817ms vs 3.1578ms), with the potential increment of accuracy with the larger sized Conv.

In the analysis of the original model, we performed a layer-wise roofline analysis with DNNRoof. In the following figure, each point has represented a layer in the model, the deeper color represents a higher timeshare of the whole network inference. The Latency distribution shows the latency distribution of layers in the roofline chart aligned with X or Y axes for a clear view of their time cost share. We marked different types of layers in different colors.

The depth-wise Conv layers are marked orange, and the other Conv layers (mainly point-wise) are red, they contribute the majority of FLOPs (total amount of float operations), but only takes about 40% of total latency. The most time is taken by the Transpose layer (blue) and the data copy layer (green), which is mainly produced by the Shuffle operation in the Shuffle Net v2.

(the sum of the layer latencies in the latency distribution graph is differ from the end-to-end latency due to the overhead of the TensorRT's integrated layer profiler)

![shufflenet_v2_x1_0-fp16-128](https://github.com/DNNRoof/DNNRoof/assets/131565613/a90059a3-0d57-4211-854c-41f739d2c118)

The Shuffle operation is the main idea of the ShuffleNet family, is used to reduce Conv FLOPs with a partition of the activation's channels, then use the Shuffle operation to mix up the channels to keep the accuracy. But the Shuffle operation is implemented by the Transpose and data copy layers in model runtime, which are memory-intensive operations, which introduced a trade-off problem between the compute and memory bandwidth.

Considering the Nvidia A100 is a powerful GPU with a high peak FLOPS with rather limited memory bandwidth, the idea for optimization is to trade off the FLOPs saving in exchange for a lower memory access amount. We can perform this by doing a full channels Conv pipeline in some stage of the network, making us able to remove the corresponding Shuffle operation without an accuracy drop.

After some testing, we found out to remove the Shuffle operation in Stage 2.1 to 2.3, 3.1 to 3.7, and 4.1 to 4.3 with full channels Conv, while keeping the Shuffle operation in Stage 2.0, 3.0, and 4.0 (the down-sampling stages of the network), will achieve the lowest inference latency on our environment. We compared their performance characters in the following table:

| Model | Batch size | Latency | Achieved TFLOPS | Achieved memory bandwidth (GB/s) | Total FLOPs (G) | Total memory access amount (MB) |
|-|-|-|-|-|-|-|
|Original| 128| 3.1578| 11916.6390| 545.6264| 37.629| 1722.959|
|Modified| 128| 2.4817| 36774.4243| 695.5578| 91.263| 1726.176|

We noticed the total memory access amount is not decreased, but it performs a better utilization of the memory bus (about 1500GB/s at peak). And the FLOPs of the Conv layers increased, but they also reached a higher FLOPS on the GPU because of their larger channel size.

The following figure shows the roofline chart of the optimized model, we cound found that the time spend on memory-intensive operations has a significant reduction.

![shufflenet_v2_x1_0-mod3 4-fp16-128](https://github.com/DNNRoof/DNNRoof/assets/131565613/afad6f81-1b3c-4f1c-8b26-8ad232fd7fce)



## BERT model evaluation

We evaluate BERT as a typical NLP model on A100. Specifically, on distilbert-base-uncased-finetuned-sst-2-english (fp32, batch size 128, token length 512), DNNRoof results in -23.8% and -2.8% errors in predictions of FLOPs and memory access, respectively. BERT reaches 85.87 TFLOPS and 780.12 GB/s on Nvidia A100. In layer-wise roofline, we found the memory copy OPs (yellow) take about 30% of the time, most of remains time has taken by MatMul OP (green), MatMul over 140 TFLOPS takes about 50% time, leading to a relatively high overall efficiency of the model.

![roofline](https://github.com/DNNRoof/DNNRoof/assets/131565613/fd2ea548-1743-4af9-af56-d3aefb891a03)
