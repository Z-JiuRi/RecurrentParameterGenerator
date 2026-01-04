**数据流程总览**
- Dataset 读取并将 4 个 LoRA 矩阵展平为 token，生成 layer_indices 与 token_indices
- DataLoader 打包成批次；Trainer 把 tokens 转成 (B, C, L)
- RPG 生成位置编码 (B, L, H) 并用 PrototypeGenerator 生成原型 (B, H, L)
- Diffusion 在训练中执行前向扩散与去噪损失，在推理中执行采样循环
- 推理将生成的 tokens 还原为原始 LoRA 矩阵形状

**Dataset → DataLoader**
- 数据结构与样本收集：
  - 目录条件与参数文件扫描，按 seed 划分样本

- 展平与切分 token：
  - 每个矩阵展平后按 token_size 切分为 num_tokens 个 token
  - 返回 tokens:(seq_len, token_size), token_indices:(seq_len,), layer_indices:(seq_len,)

- 单个样本输出：
  - tokens:(seq_len, token_size)
  - condition:(512,)
  - perm_state_indices: 标量 seed_id
  - layer_indices:(seq_len,)
  - token_indices:(seq_len,)

- DataLoader 批次：
  - tokens:(batch_size, seq_len, token_size)
  - condition:(batch_size, 512)
  - perm_state_indices:(batch_size,)
  - layer_indices:(batch_size, seq_len)
  - token_indices:(batch_size, seq_len)


**Trainer → 模型输入**
- 批次张量搬移与形状调整：
  - tokens.transpose(1, 2) → (batch_size, token_size, seq_len)
  - condition → (batch_size, 512)
  - perm_state_indices → (batch_size,)
  - layer_indices, token_indices → (batch_size, seq_len)

**RPG 前向**
- 位置编码 LayerTokenPositionEmbedding：
  - 输入: layer_indices:(B, L), token_indices:(B, L)
  - 输出: pos_emb:(B, L, hidden_dim)

- 原型生成 PrototypeGenerator：
  - 输入: condition:(B, 512), perm_state_indices:(B,), position_emb:(B, L, H)
  - 输出: prototypes:(B, H, L)

- 进入扩散：
  - RPG 将 x_0:(B, C, L), proto:(B, H, L), cond:(B, 512) 交给 Diffusion


**Prototype 生成细节（带维度）**
- 条件嵌入与置换状态嵌入：
  - cond_emb:(B, H)；perm_emb:(B, H)
  - 可随机置空为 null_embedding:(1, H) 广播至 (B, H)
- RNN 前缀与序列：
  - rnn_input0:(B, 1, H) 来自 cond_emb
  - rnn_input1:(B, 1, H) 来自 perm_emb
  - combined_input:(B, L+2, H) = [rnn_input0, rnn_input1, position_emb]
  - rnn_output:(B, L+2, H) → prototype_proj → (B, L+2, H)
  - 只返回位置部分，转置为 (B, H, L)

**Diffusion 训练（DDPM）**
- 时间步采样：
  - t:(B,)
- 前向扩散：
  - x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
  - 形状: x_t:(B, C, L), noise:(B, C, L)
- 去噪预测：
  - denoiser(x_t, t, proto, cond) → model_output:(B, C, L)
  - 根据 prediction_type ∈ {eps, x, v} 计算 target 与 pred_x0
- 损失与指标：
  - loss = MSE(model_output, target)
  - 额外指标: cos、euclidean，附带 pre 与 tgt

**UNet 去噪（作为 denoiser）**
- 输入/输出维度：
  - 输入: x:(B, C, L), time:(B,), proto:(B, C, L), cond:(B, 512)
  - 输出: (B, C, L)
- 关键处理：
  - 原型通道对齐并相加: proto_proj → x = x + proto
  - 时间嵌入: TimeMLPEmbedding → t:(B, 4*base_dim)
  - 编码与下采样/中间层/上采样，残差与注意力按配置

**推理流程**
- 入口与构建索引：
  - 从 condition:(B, 512) 构造 layer_indices:(B, L), token_indices:(B, L)
- 采样：
  - model.sample(proto:(B, C, L), cond:(B, 512), use_ddim, steps) → (B, C, L)
- 还原为矩阵：
  - 先转置为 (B, L, token_size)，按层切片并展平，再 reshape 为原始形状
  - 元素数量校验确保匹配

**维度示例（基于当前配置）**
- 关键参数：
  - token_size = 128
  - hidden_dim (RPG/UNet) = 128
  - cond_dim = 512
  - 原始形状:
    - a1:(2, 64) → 128 元素 → 1 token
    - b1:(2048, 2) → 4096 元素 → 32 tokens
    - a2:(2, 2048) → 4096 元素 → 32 tokens
    - b2:(64, 2) → 128 元素 → 1 token
- 总序列长度：
  - seq_len = 1 + 32 + 32 + 1 = 66
- 训练时张量维度：
  - tokens:(B, 66, 128) → 转置后 (B, 128, 66)
  - condition:(B, 512)
  - layer_indices:(B, 66)
  - token_indices:(B, 66)
  - position_emb:(B, 66, 128)
  - prototypes:(B, 128, 66)
  - denoiser输入/输出:(B, 128, 66)
  - noise/x_t/target:(B, 128, 66)
- 推理时张量维度：
  - sample 输出:(B, 128, 66) → 转置为 (B, 66, 128)
  - 还原矩阵：
    - a1:(B, 2, 64)
    - b1:(B, 2048, 2)
    - a2:(B, 2, 2048)
    - b2:(B, 64, 2)