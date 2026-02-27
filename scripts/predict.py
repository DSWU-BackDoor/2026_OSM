import argparse
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import torch
import torch.nn.functional as F

from train_graphsage import try_import_pyg, PyGSAGE, TorchSAGE
# 만약 scripts/ 폴더에서 모듈 import가 안 되면 아래처럼 바꿔야 할 수 있음
# from scripts.train_graphsage import try_import_pyg, PyGSAGE, TorchSAGE


@dataclass
class GraphData:
    x: torch.Tensor                 # [N, F] node feature matrix
    edge_index: torch.Tensor        # [2, E] edge list (directed)
    y: torch.Tensor                 # [N] node label (unlabeled: -1)
    train_mask: torch.Tensor        # [N] bool
    val_mask: torch.Tensor          # [N] bool
    test_mask: torch.Tensor         # [N] bool
    node_id: List[str]              # index -> original id (e.g., object_id)
    id_map: Dict[str, int]          # original id -> index


def main():
    ''' GraphSAGE 예측 스크립트: test_mask 노드에 대해 확률/예측값을 CSV로 저장 '''

    ''' (1) CLI 인자 파싱 '''
    # --graph : build_graph.py가 저장한 그래프 파일(.pt)
    # --ckpt  : train_graphsage.py가 저장한 모델 체크포인트(.pt)
    # --out   : 예측 결과를 저장할 CSV 파일 경로
    # --hidden: 학습 시 사용한 hidden dim과 반드시 동일해야 state_dict shape이 맞음
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="graph.pt")
    ap.add_argument("--ckpt", default="graphsage_model.pt")
    ap.add_argument("--out", default="gnn_predictions.csv")
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args()

    ''' (2) 그래프 로드 '''
    # torch.save로 GraphData 인스턴스를 저장했기 때문에,
    # 이 파일에도 GraphData 클래스 정의가 있어야 torch.load가 정상 동작함
    graph: GraphData = torch.load(args.graph, weights_only=False)

    # 그래프 텐서 추출
    x = graph.x
    edge_index = graph.edge_index
    y = graph.y
    test_mask = graph.test_mask

    ''' (3) 체크포인트 로드 '''
    # train_graphsage.py에서 {"state_dict": ..., "use_pyg": ...} 형태로 저장
    ckpt = torch.load(args.ckpt, weights_only=False)
    use_pyg = ckpt["use_pyg"]

    ''' (4) 모델 생성 및 가중치 로드 '''
    # binary classification 가정: out_dim=2
    out_dim = 2

    if use_pyg:
        # PyG 기반으로 학습된 체크포인트라면 torch_geometric이 반드시 필요
        SAGEConv = try_import_pyg()
        if SAGEConv is None:
            raise RuntimeError("Checkpoint expects PyG, but torch_geometric is not available.")

        # 학습과 동일한 구조로 모델 생성 후 가중치 로드
        model = PyGSAGE(SAGEConv, x.size(1), args.hidden, out_dim)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # PyG 모델은 forward(x, edge_index)
        logits = model(x, edge_index)

    else:
        # 순수 PyTorch(TorchSAGE)로 학습된 체크포인트
        # TorchSAGE는 init 시 edge_index 기반 adjacency list를 내부 구성함
        model = TorchSAGE(
            x.size(1),
            args.hidden,
            out_dim,
            edge_index=edge_index,
            num_nodes=x.size(0),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # TorchSAGE 모델은 forward(x)
        logits = model(x)

    ''' (5) 확률/예측값 계산 '''
    # logits: [N, 2] -> softmax -> class=1 확률
    prob = F.softmax(logits, dim=1)[:, 1]
    pred = (prob >= 0.5).long()

    ''' (6) test_mask 노드만 결과 CSV로 저장 '''
    test_idx = test_mask.nonzero(as_tuple=False).view(-1)
    if test_idx.numel() == 0:
        raise RuntimeError("test_mask has 0 nodes. Check split ratios or labels.")

    rows = []
    for idx in test_idx.tolist():
        rows.append({
            "node_id": graph.node_id[idx],      # 원본 id 복원
            "y_true": int(y[idx].item()),       # 정답 라벨
            "y_pred": int(pred[idx].item()),    # 예측 라벨
            "y_prob": float(prob[idx].item()),  # class=1 확률
        })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    ''' (7) 완료 로그 출력 '''
    print(f"saved: {args.out}")
    print(f"rows: {len(df)} (should equal test nodes: {test_idx.numel()})")


if __name__ == "__main__":
    main()