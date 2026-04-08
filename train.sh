# python train.py --datadir=/home/zhengqingfeng/data/BDQ -b 6

# CUDA_VISIBLE_DEVICES=1 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --work_dir results/Feature_1e_3_BFDQ_cut0_2_alpha2
# python train.py --datadir=/home/zhengqingfeng/data/featureNC -b 6 --lr 0.001 --work_dir results/noAnonyfeatureNClr1e_3
# --show_model
# CUDA_VISIBLE_DEVICES=3 python3 noAnony.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/noAnonyfeature_1e_3_allpretrain

# CUDA_VISIBLE_DEVICES=3 python3 noAnony.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/noAnonyfeature_1e_3__allpretrain

# CUDA_VISIBLE_DEVICES=1 python3 noAnony.py --datadir=/data/zhengqingfeng/特征提取/H264/feature_map_dir/nc3c_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/noAnonyNc3c_1e_3_allpretrain

CUDA_VISIBLE_DEVICES=2 python3 action.py --datadir=/data/zhengqingfeng/SBU_/BDQ -b 3 --lr 0.001 --work_dir actionAblation/Origin_1e_3_action_I3D_R101_

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/KTH_/high_video_frame -b 3 --dataset KTH --lr 0.001 --alpha 2 --work_dir KTHresults/Origin_1e_3_BDQ_alpha2_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/KTH_/high_video_frame -b 3 --dataset KTH --lr 0.001 --alpha 2 --work_dir KTHresults/Origin_1e_3_BDQ_alpha2__pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/KTH_/KTH_High -b 3 --dataset KTH --lr 0.001 --alpha 2 --work_dir KTHresults/Feature_1e_3_BDQ_alpha2_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/KTH_/KTH_High -b 3 --dataset KTH --lr 0.001 --alpha 2 --work_dir KTHresults/Feature_1e_3_BDQ_alpha2_pretrain

# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/BDQ -b 3 --lr 0.001 --alpha 6 --work_dir results/Origin_1e_3_BDQ_alpha6__pretrain

# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/BDQ -b 3 --lr 0.001 --alpha 6 --work_dir results/Origin_1e_3_BDQ_alpha6___pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/BDQ -b 3 --lr 0.001 --alpha 8 --work_dir results/Origin_1e_3_BDQ_alpha8__pretrain


# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 2 --backbone_net i3dBDQ --work_dir actionAblation/Feature_1e_3_BFDQ_alpha2_pretrain

# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ2_alpha4_cutoff_0.2_pretrain
# 
# CUDA_VISIBLE_DEVICES=0 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/Feature_1e_3_BFDQ2_alpha6_cutoff_0.0_pretrain

# CUDA_VISIBLE_DEVICES=1 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/Feature_1e_3_BFDQ2_alpha6_cutoff_1.0___pretrain

# CUDA_VISIBLE_DEVICES=1 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/Feature_1e_3_BFDQ2_alpha6_cutoff_1.0_pretrain

# CUDA_VISIBLE_DEVICES=0 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/Feature_1e_3_BFDQ2_alpha6_cutoff_0.2____pretrain

# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir results/Feature_1e_3_BFDQ2_alpha6_cutoff_0.6_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ_alpha4_cutoff_0.5_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ_alpha4_cutoff_0.6_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ_alpha4_cutoff_0.7_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ_alpha4_cutoff_0.8_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ_alpha4_cutoff_0.9_pretrain

# CUDA_VISIBLE_DEVICES=2 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 4 --work_dir results/Feature_1e_3_BFDQ_alpha4_cutoff_0.0_pretrain



# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 15 --work_dir results/Feature_1e_3_BFDQ_alpha15_pretrain

# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 20 --work_dir results/Feature_1e_3_BFDQ_alpha20_pretrain

# CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 50 --work_dir results/Feature_1e_3_BFDQ_alpha50_pretrain

# CUDA_VISIBLE_DEVICES=1 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --work_dir results/Feature_1e_3_BFDQ_cut0_2__alpha2

# CUDA_VISIBLE_DEVICES=1 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --work_dir results/Feature_1e_3_BFDQ_cut0_2___alpha2

# CUDA_VISIBLE_DEVICES=1 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --work_dir results/Feature_1e_3_BFDQ_cut0_2___alpha2

# CUDA_VISIBLE_DEVICES=1 python3 process.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir actionAblation/test

# CUDA_VISIBLE_DEVICES=1 python3 action.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir actionAblation/I3D101___


# 变体动作识别

# CUDA_VISIBLE_DEVICES=1 python3 action.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir actionAblation/Feature_1e_3_i3dR50

# CUDA_VISIBLE_DEVICES=1 python3 action.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --alpha 6 --work_dir actionAblation/Feature_1e_3_i3dR50


# nohup ./train.sh > /dev/null 2>&1 &