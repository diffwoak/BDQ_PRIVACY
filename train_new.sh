# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.6 --work_dir results/adv_SBU_batch_8_cutoff_0_6 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.4 --work_dir results/adv_SBU_batch_8_cutoff_0_4 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.8 --work_dir results/adv_SBU_batch_8_cutoff_0_8 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 1.0 --work_dir results/adv_SBU_batch_8_cutoff_1_0 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 16 --lr 0.008 --cutoff 0.4 --work_dir results/adv_SBU_batch_16_cutoff_0_4 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 16 --lr 0.008 --cutoff 0.2 --work_dir results/adv_SBU_batch_16_cutoff_0_2 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 16 --lr 0.008 --cutoff 0.6 --work_dir results/adv_SBU_batch_16_cutoff_0_6 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 16 --lr 0.008 --cutoff 0.8 --work_dir results/adv_SBU_batch_16_cutoff_0_8 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 16 --lr 0.008 --cutoff 1.0 --work_dir results/adv_SBU_batch_16_cutoff_1_0 --epochs 50 --groups 16


#三个重复
# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --work_dir results/adv_SBU_batch_4_origin_1 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --work_dir results/adv_SBU_batch_4_origin_2 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --work_dir results/adv_SBU_batch_4_origin_3 --epochs 50 --groups 16

#不同alpha+weight-decay
# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.4 --alpha 8 --work_dir results/adv_SBU_batch_8_alpha_8 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.4 --alpha 10 --work_dir results/adv_SBU_batch_8_alpha_10 --epochs 50 --groups 16

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.4 --alpha 10 --work_dir results/adv_SBU_batch_8_alpha_10_wd_1e4 --epochs 50 --groups 16 --weight-decay 1e-4

# batch = 4
# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --alpha 10 --work_dir results/adv_SBU_batch_4_alpha_10 --epochs 50

# python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --alpha 8 --work_dir results/adv_SBU_batch_4_alpha_8 --epochs 50

python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --alpha 8 --work_dir results/adv_SBU_batch_4_alpha_8_freq --epochs 50

python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --alpha 6 --work_dir results/adv_SBU_batch_4_alpha_6_freq --epochs 50

python3 train.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 4 --lr 0.002 --cutoff 0.4 --alpha 10 --work_dir results/adv_SBU_batch_4_alpha_10_freq --epochs 50


# CSPNet
python3 train_cspnet.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.4 --work_dir results/mycsp_SBU_a_0_5 --epochs 50 --groups 16 --alpha 1 --pretrained /root/BDQ_PRIVACY/results/cspnet_pretrain_g3_b16_small/model_target_last.ckpt --augmentor_ver v3

python3 train_cspnet.py --datadir=/root/BDQ_PRIVACY/data/SBU_/mvd_filter -b 8 --lr 0.004 --cutoff 0.4 --work_dir results/mycsp_SBU_a_0_2 --epochs 50 --groups 16 --alpha 0.5 --pretrained /root/BDQ_PRIVACY/results/cspnet_pretrain_g3_b16_small/model_target_last.ckpt --augmentor_ver v3