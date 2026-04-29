"""
hypboltz 示例：WN18RR 知识图谱曲率估计与Boltzmann采样
"""
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import hypboltz as hb

def main():
    print("=" * 60)
    print("hypboltz 示例：WN18RR 知识图谱")
    print("=" * 60)

    # 1. 加载数据
    data_dir = os.path.join(os.path.dirname(__file__), 'data', 'wn18rr')
    edges = []
    entities = set()
    relations = set()
    for split in ['train.txt', 'valid.txt', 'test.txt']:
        path = os.path.join(data_dir, split)
        if os.path.exists(path):
            with open(path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) != 3:
                        continue
                    h, r, t = parts
                    edges.append((h, r, t))
                    entities.add(h)
                    entities.add(t)
                    relations.add(r)

    num_entities = len(entities)
    num_relations = len(relations)
    num_edges = len(edges)
    print(f"\n数据集统计:")
    print(f"  实体数: {num_entities}")
    print(f"  关系数: {num_relations}")
    print(f"  三元组数: {num_edges}")

    # 2. 构建edge_index（去重无向边）
    edge_set = set()
    for h, r, t in edges:
        edge_set.add((h, t))
        edge_set.add((t, h))

    entity_to_id = {e: i for i, e in enumerate(sorted(entities))}
    edge_list = [(entity_to_id[h], entity_to_id[t]) for h, t in edge_set]
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    print(f"  无向边数: {edge_index.shape[1]}")

    # 3. 曲率自动估计（使用子图采样加速，WN18RR有4万+节点，全量BFS太慢）
    print(f"\n--- 曲率自动估计（子图采样） ---")
    print(f"  注：WN18RR有{num_entities}个实体，使用最大连通分量的子图进行曲率估计")
    import random
    random.seed(42)

    # BFS提取最大连通分量并采样子图
    adj_full = [[] for _ in range(num_entities)]
    src_np = edge_index[0].numpy()
    dst_np = edge_index[1].numpy()
    for s, d in zip(src_np, dst_np):
        adj_full[int(s)].append(int(d))

    # 找最大连通分量
    visited = set()
    largest_cc = set()
    for start in range(num_entities):
        if start in visited:
            continue
        queue = [start]
        cc = set()
        while queue:
            node = queue.pop()
            if node in cc:
                continue
            cc.add(node)
            visited.add(node)
            for nb in adj_full[node]:
                if nb not in cc:
                    queue.append(nb)
        if len(cc) > len(largest_cc):
            largest_cc = cc

    print(f"  最大连通分量大小: {len(largest_cc)}")

    # 从最大连通分量中随机采样子图（最多2000个节点）
    sample_nodes = set(random.sample(list(largest_cc), min(2000, len(largest_cc))))
    # 扩展：加入采样节点的邻居（1跳），使子图更连通
    expanded = set(sample_nodes)
    for n in sample_nodes:
        for nb in adj_full[n]:
            expanded.add(nb)
    sub_nodes = sorted(expanded)
    node_map = {n: i for i, n in enumerate(sub_nodes)}
    num_sub = len(sub_nodes)

    sub_edges = []
    for s, d in zip(src_np, dst_np):
        if int(s) in node_map and int(d) in node_map:
            sub_edges.append((node_map[int(s)], node_map[int(d)]))
    # 去重
    sub_edges = list(set(sub_edges))
    sub_edge_index = torch.tensor(sub_edges, dtype=torch.long).t().contiguous()

    print(f"  子图节点数: {num_sub}, 子图边数: {sub_edge_index.shape[1]}")

    result = hb.estimate_curvature(sub_edge_index, num_sub)
    delta_norm = result['delta'] / result['diam'] if result['diam'] > 0 else 0.0
    print(f"  Gromov delta/diam: {delta_norm:.4f}")
    print(f"  环密度 rho_cycle: {result['rho_cycle']:.4f}")
    print(f"  Betti数 b1: {result['b1']}")
    print(f"  K_tree: {result['K_tree']:.4f}")
    print(f"  K_opt: {result['K_opt']:.4f}")
    print(f"  (论文报告最优值 ~ -1.00)")

    # 4. 配分函数计算
    print(f"\n--- 配分函数计算 ---")
    K = result['K_opt']
    d = 2  # 典型嵌入维度
    for tau in [0.01, 0.1, 1.0, 5.0]:
        Z = hb.partition_function(K, tau, d)
        print(f"  Z(K={K:.3f}, tau={tau}, d={d}) = {Z:.6e}")

    # 5. 共形因子计算
    print(f"\n--- 共形因子计算 ---")
    for tau in [0.01, 0.1, 1.0, 5.0]:
        c = hb.conformal_factor(K, tau, d)
        print(f"  c(K={K:.3f}, tau={tau}, d={d}) = {c:.4f}")

    # 6. Fisher信息恒等式验证
    print(f"\n--- Fisher信息恒等式验证 ---")
    tau = 1.0
    info = hb.fisher_conformal_factor(K, tau, d)
    fid = info['fisher_identity']
    print(f"  J2/I = {fid['J2_over_I']:.6f}")
    print(f"  tau*d(logZ)/d(tau) = {fid['tau_dlogZ_dtau']:.6f}")
    print(f"  相对误差: {fid['relative_error']:.2e}")

    # 7. Boltzmann采样演示
    print(f"\n--- Boltzmann采样演示 ---")
    torch.manual_seed(42)
    d_embed = 2
    num_samples = 1000
    x = torch.zeros(num_samples, d_embed)  # 从原点采样
    tau = 1.0
    c = hb.conformal_factor(K, tau, d_embed)

    samples, sample_info = hb.boltzmann_sample(x, K=K, tau=tau, c=c)
    print(f"  采样{num_samples}个点，维度={d_embed}")
    print(f"  范数范围: [{samples.norm(dim=-1).min():.4f}, {samples.norm(dim=-1).max():.4f}]")
    print(f"  平均范数: {samples.norm(dim=-1).mean():.4f}")
    print(f"  共形因子 c = {c:.4f}")

    # 8. 重要性加权演示
    print(f"\n--- 重要性加权演示 ---")
    weights = hb.importance_weight(samples, x, K=K, tau=tau, c=c)
    print(f"  权重范围: [{weights.min():.4f}, {weights.max():.4f}]")
    print(f"  权重均值: {weights.mean():.4f}")
    print(f"  权重标准差: {weights.std():.4f}")
    ess = (weights.sum()**2 / (weights**2).sum()).item()
    print(f"  ESS (有效样本量): {ess:.1f} / {num_samples}")

    print(f"\n" + "=" * 60)
    print("示例完成！")
    print("=" * 60)

if __name__ == '__main__':
    main()
