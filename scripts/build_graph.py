import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
import torch

@dataclass
class GraphData:
    x: torch.Tensor                 # [N, F]
    edge_index: torch.Tensor        # [2, E]
    y: torch.Tensor                 # [N]  (unlabeled: -1)
    train_mask: torch.Tensor        # [N] bool
    val_mask: torch.Tensor          # [N] bool
    test_mask: torch.Tensor         # [N] bool
    node_id: List[str]              # index -> original node_id
    id_map: Dict[str, int]          # original node_id -> index

''' nodes.csv, edges.csv, labels.csv를 입력으로 받아 실제 GNN 학습용 그래프 객체 생성 '''

def build_graph(
    nodes_csv: str,
    edges_csv: str,
    labels_csv: Optional[str],
    out_path: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> GraphData:
    
    # seed 고정 
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ''' (1) nodes.csv 로드 및 node feature tensor 생성'''

    # nodes.csv 로드 
    nodes_df = pd.read_csv(nodes_csv)

    # node_id 컬럼 탐색 
    node_id_col = "object_id" 
    if node_id_col not in nodes_df.columns:
        raise ValueError("[nodes.csv] 'object_id' column not found.")
    
    # node_id 리스트 생성
    node_ids = nodes_df[node_id_col].astype(str).tolist()

    # original node_id -> index 매핑 생성
    id_map = {nid: i for i, nid in enumerate(node_ids)}
    N = len(node_ids)

    # feature columns만 남기기 (id 컬럼 제거)
    feat_df = nodes_df.drop(columns=[node_id_col])
    
    # 수치형 변환 (변환 불가값은 NaN -> 0.0으로 대체)
    feat_df = feat_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    
    # feature tensor 생성: x [N, F]
    x = torch.tensor(feat_df.values, dtype=torch.float32)
    F = x.size(1)

    ''' (2) edges.csv 로드 및 edge_index 생성 '''

    # edges.csv 로드
    edges_df = pd.read_csv(edges_csv)

    # src/dst 컬럼 탐색
    src_col = "source"
    dst_col = "target"
    if src_col not in edges_df.columns or dst_col not in edges_df.columns:
        raise ValueError("[edges.csv] 'source' or 'target' column not found.")
    
    # src/dst 원본 id를 문자열로 통일
    src_raw = edges_df[src_col].astype(str).tolist()
    dst_raw = edges_df[dst_col].astype(str).tolist()

    # src/dst를 node index로 매핑 (nodes에 없는 id는 제외)
    src_idx = []
    dst_idx = []
    for s, d in zip(src_raw, dst_raw):
        if s in id_map and d in id_map:
            src_idx.append(id_map[s])
            dst_idx.append(id_map[d])

    # 유효 edge가 없다면 중단
    if len(src_idx) == 0:
        raise ValueError("No valid edges after mapping (src/dst not matching nodes.csv node_ids).")

    # edge_index tensor 생성: [2, E]
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    E = edge_index.size(1)

    ''' (3) labels.csv 로드 및 label tensor 생성 (unlabeled=-1) '''

    # 기본 라벨 텐서: 전부 -1로 초기화
    y = torch.full((N,), -1, dtype=torch.long)
    
    # 라벨이 있는 노드 index를 따로 모아두기
    labeled_idx = []

    # labels.csv가 제공되고 파일이 존재할 때만 로드
    if labels_csv and os.path.exists(labels_csv):
        labels_df = pd.read_csv(labels_csv)
        
        # 고정 스키마 검증: object_id, label 컬럼 존재 확인
        required_label_cols = {"object_id", "label"}
        if not required_label_cols.issubset(set(labels_df.columns)):
            raise ValueError(f"[labels.csv] required columns {required_label_cols} not found. columns={list(labels_df.columns)}")

        # labels의 object_id도 문자열로 통일 
        labels_df["object_id"] = labels_df["object_id"].astype(float).astype("int64").astype(str)
        label_obj_ids = labels_df["object_id"].astype(str).tolist()
        label_vals = labels_df["label"].tolist()

        # y 채우기 + labeled_idx 기록
        for oid, lab in zip(label_obj_ids, label_vals):
            if oid in id_map:
                idx = id_map[oid]
                y[idx] = int(lab)
                labeled_idx.append(idx)

    # labeled index 정리 (중복 제거 + 정렬)
    labeled_idx = sorted(set(labeled_idx))
    L = len(labeled_idx)

    ''' (4) train/val/test mask 생성 (labeled 노드만 분할) '''

    # 전체 노드에 대해 mask 텐서 생성 (기본 False)
    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)

    # 라벨이 존재할 때만 분할 수행
    if L > 0:
        
        # labeled 노드 인덱스를 shuffle (seed 고정)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(labeled_idx).tolist()

        # train/val 개수 계산
        n_train = int(L * train_ratio)
        n_val = int(L * val_ratio)
        n_test = L - n_train - n_val

        # 나머지는 test로 처리
        train_ids = perm[:n_train]
        val_ids = perm[n_train:n_train + n_val]
        test_ids = perm[n_train + n_val:]

        # mask에 반영
        train_mask[train_ids] = True
        val_mask[val_ids] = True
        test_mask[test_ids] = True

    ''' (5) GraphData 객체 생성 및 저장 '''
    
    # GraphData로 묶어서 반환/저장
    graph = GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        node_id=node_ids,
        id_map=id_map
    )

    # torch 파일로 저장
    torch.save(graph, out_path)

    ''' (6) 완료 로그 출력 '''

    print(f"#nodes: {N}")
    print(f"#edges: {E}")
    print(f"feature_dim: {F}")
    print(f"labeled_nodes: {L}")
    print(f"saved: {out_path}")

    return graph


def main():

    # CLI 인자 정의
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", required=True)
    ap.add_argument("--edges", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default="graph.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    args = ap.parse_args()

    # 그래프 생성 
    build_graph(
        nodes_csv=args.nodes,
        edges_csv=args.edges,
        labels_csv=args.labels,
        out_path=args.out,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

if __name__ == "__main__":
    main()