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

With DNNRoof, We found the inefficiency of depth-wise Conv in the early stages, we add a simple optimization of replacing the depth-wise and point-wise Conv combination with a standard Conv in the Stage2 of the model. This produced a 1.7% increase in inference latency (3.1214ms vs 3.1762ms) on Nvidia A100 (fp16, batch size 128), with the potential increment of accuracy with the standard Conv.

In the original model, the depth-wise Conv in stage2 is marked red, and the point-wise Conv in stage2 is marked green. We could see these depth-wise Conv is having a low FLOPS (float operations per second) because of its low arithmetic intensity. (the accumulation of layer latency is not the same as the end-to-end latency due to the overhead of the TensorRT's integrated layer profiler).
![shufflenet_v2_x1_0-fp16](https://github.com/DNNRoof/DNNRoof/assets/131565613/9d148aa6-bce4-4295-9172-64d9db193b7b)

In our modified model, we replace these depth-wise and point-wise Conv with a standard Conv (green), the time saved by the removal of depth-wise Conv can cover up the increased latency by the higher FLOPs (total amount of float operations) of the standard Conv.
![shufflenet_v2_x1_0-mod2-fp16](https://github.com/DNNRoof/DNNRoof/assets/131565613/2c8303fd-d001-4bc2-87fd-0ac112c3a644)


## BERT model evaluation

We evaluate BERT as a typical NLP model on A100. Specifically, on distilbert-base-uncased-finetuned-sst-2-english (fp32, batch size 128, token length 512), DNNRoof results in -23.8% and -2.8% errors in predictions of FLOPs and memory access, respectively. BERT reaches 85.87 TFLOPS and 780.12 GB/s on Nvidia A100. In layer-wise roofline, we found the memory copy OPs (yellow) take about 30% of the time, most of remains time has taken by MatMul OP (green), MatMul over 140 TFLOPS takes about 50% time, leading to a relatively high overall efficiency of the model.

![roofline](https://github.com/DNNRoof/DNNRoof/assets/131565613/fd2ea548-1743-4af9-af56-d3aefb891a03)
