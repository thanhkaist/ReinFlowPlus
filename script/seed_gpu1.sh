for seed in 4 5 6 7 8
do
    python ./script/run.py --config-dir=cfg/gym/finetune/Humanoid-v3 --config-name=ft_ppo_reflow_mlp.yaml device=cuda:0 train.trust_region_mode=spo train.spo_clip_coef=0.01 seed=$seed
done


for seed in 4 5 6 7 8
do
    python ./script/run.py --config-dir=cfg/gym/finetune/walker2d-v2 --config-name=ft_ppo_shortcut_mlp.yaml device=cuda:0 train.trust_region_mode=spo train.spo_clip_coef=0.01 seed=$seed
done