import argparse
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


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


''' PyG(torch_geometric) 사용 가능 여부 확인: 가능하면 PyG GraphSAGE 사용 '''

def try_import_pyg():
    # torch_geometric이 설치되어 있으면 SAGEConv를 import해서 반환
    try:
        from torch_geometric.nn import SAGEConv  # type: ignore
        return SAGEConv
    # 설치되어 있지 않거나 import 실패 시 None 반환
    except Exception:
        return None


''' PyG가 없을 때 사용할 순수 PyTorch GraphSAGE(Mean Aggregator) 구현을 위한 adjacency list 구성 '''

def build_adj_list(edge_index: torch.Tensor, num_nodes: int):
    # edge_index: [2, E] (directed)
    # src: source 노드 인덱스 리스트
    # dst: target 노드 인덱스 리스트
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()

    # 각 노드 v에 대해 "in-neighbors" 리스트를 저장할 adj 생성
    adj = [[] for _ in range(num_nodes)]

    # 방향 그래프 기준으로 dst에 src를 in-neighbor로 추가
    for s, d in zip(src, dst):
        adj[d].append(s)  # in-neighbors

    return adj


''' PyG 미사용 환경: 순수 PyTorch Mean Aggregator 기반 GraphSAGE 모델 '''

class TorchSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, edge_index: torch.Tensor, num_nodes: int):
        super().__init__()

        # edge_index로 adjacency list 생성 (in-neighbors 기반)
        self.adj = build_adj_list(edge_index, num_nodes)

        # GraphSAGE는 [self_feature || neighbor_agg] 형태로 concat하므로 입력 차원은 2배
        self.lin1 = nn.Linear(in_dim * 2, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim * 2, out_dim)

    def mean_agg(self, x: torch.Tensor) -> torch.Tensor:
        '''이웃 노드 feature의 평균을 계산하는 mean aggregator (느린 dense loop 버전)'''
        # x: [N, F]
        N, _ = x.size()

        # out: [N, F] (각 노드의 neighbor mean feature)
        out = torch.zeros_like(x)

        # 모든 노드를 순회하며 이웃 평균 계산
        for v in range(N):
            neigh = self.adj[v]

            # 이웃이 없으면 0 벡터로 처리
            if len(neigh) == 0:
                out[v] = 0.0
            # 이웃이 있으면 평균 집계
            else:
                out[v] = x[neigh].mean(dim=0)

        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''2-layer GraphSAGE forward: (self||mean(nei)) -> Linear -> ReLU -> (self||mean(nei)) -> Linear'''
        # 1-hop neighbor aggregation
        h_nei = self.mean_agg(x)

        # self feature와 neighbor mean을 concat
        h = torch.cat([x, h_nei], dim=1)

        # 1st layer + activation
        h = F.relu(self.lin1(h))

        # 2-hop neighbor aggregation (hidden space에서 다시 mean)
        h_nei2 = self.mean_agg(h)

        # hidden self와 hidden neighbor mean concat
        h2 = torch.cat([h, h_nei2], dim=1)

        # 2nd layer (logits)
        out = self.lin2(h2)
        return out


''' PyG 사용 환경: torch_geometric.nn.SAGEConv 기반 GraphSAGE 모델 '''

class PyGSAGE(nn.Module):
    def __init__(self, SAGEConv, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()

        # PyG SAGEConv 2-layer 구성
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        # 1st GraphSAGE convolution
        h = self.conv1(x, edge_index)

        # activation
        h = F.relu(h)

        # 2nd convolution -> logits
        out = self.conv2(h, edge_index)
        return out


def main():
    '''그래프 로드 -> 모델 선택(PyG/순수Torch) -> 학습/검증 -> 체크포인트 저장'''

    ''' (1) CLI 인자 파싱 '''
    # graph.pt 경로, epoch 수, learning rate, hidden dim을 입력받음
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="graph.pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args()

    ''' (2) 그래프 로드 및 텐서 추출 '''
    # build_graph.py에서 저장한 graph.pt 로드
    graph = torch.load(args.graph, weights_only=False)

    # 노드 feature / edge_index / label / mask 추출
    x = graph.x
    edge_index = graph.edge_index
    y = graph.y
    train_mask = graph.train_mask
    val_mask = graph.val_mask

    ''' (3) 분류 설정: binary classification 기준 out_dim=2 '''
    # labels가 {0,1}이라고 가정
    out_dim = 2

    ''' (4) PyG 사용 가능 여부 확인 후 모델 선택 '''
    SAGEConv = try_import_pyg()
    if SAGEConv is not None:
        # PyG 기반 GraphSAGE 모델
        model = PyGSAGE(SAGEConv, x.size(1), args.hidden, out_dim)
        use_pyg = True
    else:
        # 순수 PyTorch 기반 GraphSAGE 모델 (느릴 수 있음)
        model = TorchSAGE(x.size(1), args.hidden, out_dim, edge_index=edge_index, num_nodes=x.size(0))
        use_pyg = False

    ''' (5) Optimizer / Loss 설정 '''
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # train_mask가 비어있으면 학습 불가능하므로 방지
    if train_mask.sum().item() == 0:
        raise RuntimeError("train_mask has 0 labeled nodes. Check labels.csv or split ratios.")

    # 분류 손실 함수 (CrossEntropy: logits + 정수 라벨)
    loss_fn = nn.CrossEntropyLoss()

    ''' (6) 학습 루프 (train loss + val loss 출력) '''
    model.train()
    for epoch in range(1, args.epochs + 1):
        # gradient 초기화
        optimizer.zero_grad()

        # forward (PyG/순수Torch 분기)
        if use_pyg:
            logits = model(x, edge_index)
        else:
            logits = model(x)

        # train_mask에 해당하는 노드만 loss 계산
        loss = loss_fn(logits[train_mask], y[train_mask])

        # backprop + update
        loss.backward()
        optimizer.step()

        ''' (7) 간단 validation loss 계산 '''
        with torch.no_grad():
            model.eval()

            # eval forward
            if use_pyg:
                logits_eval = model(x, edge_index)
            else:
                logits_eval = model(x)

            # val_mask가 있으면 val_loss 계산
            val_loss = None
            if val_mask.sum().item() > 0:
                val_loss = loss_fn(logits_eval[val_mask], y[val_mask]).item()

            # 다시 train 모드로 복귀
            model.train()

        # 로그 출력
        if val_loss is None:
            print(f"Epoch {epoch} | loss: {loss.item():.4f}")
        else:
            print(f"Epoch {epoch} | loss: {loss.item():.4f} | val_loss: {val_loss:.4f}")

    ''' (8) 학습된 모델 저장 '''
    # PyG 사용 여부와 state_dict를 함께 저장
    torch.save({"state_dict": model.state_dict(), "use_pyg": use_pyg}, "graphsage_model.pt")
    print("saved: graphsage_model.pt")


if __name__ == "__main__":
    main()