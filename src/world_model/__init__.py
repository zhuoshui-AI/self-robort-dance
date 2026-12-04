"""世界模型模块：可微分动力学、转移回放、想象 rollout 与舞蹈策略。

对应 SuperMimic（arXiv:2610.28480）的两段式训练：
    阶段 1  src.world_model.train          用真实仿真转移拟合世界模型
    阶段 2  src.world_model.train_policy  在世界模型里 BPTT 训练策略
"""
