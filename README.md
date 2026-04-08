# 基于对抗训练匿名化的隐私保护动作识别方法


172.18.185.235

/data/zhengqingfeng/src/BDQ_PrivacyAR/action-recognition-pytorch-entropy2

## 训练 测试

训练 train.sh

由于原始 repo test 代码有错误，使用 val 的结果作为最终结果。

test 只做了可视化推理

核心 /data/zhengqingfeng/src/BDQ_PrivacyAR/action-recognition-pytorch-entropy2/models/threed_models/degradNet.py

其余 参考原始 BDQ 方法 https://arxiv.org/abs/2208.02459

结果大部分在 results 目录

## 时间

我们的方法测试 加密和解码器分析总时间
 
其余对比的方法，测试  模型推理时间 + 提前测试好的 若干帧视频编码和解码的时间

解码：video2frame.sh

编码：类似下面的 # 帧合成视频

ffmpeg -f image2  -framerate 10 -i %06d.png output.mp4

## 传输实验

参考这个目录 /data/zhengqingfeng/SBU_/trans，是准备的视频

安卓手机安装 termux，传输对应的若干种类的视频存储形式，到自己购买的云服务器或者校内服务器，

time 计算时间
