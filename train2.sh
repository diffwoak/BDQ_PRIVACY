# python train.py --datadir=/home/zhengqingfeng/data/BDQ -b 6

CUDA_VISIBLE_DEVICES=3 python3 train.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 8 --lr 0.001 --work_dir results/Feature_1e_3_BFDQ_alpha15_pretrain

# python train.py --datadir=/home/zhengqingfeng/data/featureNC -b 6 --lr 0.001 --work_dir results/noAnonyfeatureNClr1e_3
# --show_model

CUDA_VISIBLE_DEVICES=3 python3 action.py --datadir=/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter -b 3 --lr 0.001 --work_dir results/Feature_1e_3_BFDQ_alpha15_pretrain


# nohup ./train.sh > /dev/null 2>&1 &