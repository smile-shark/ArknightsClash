import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
import random


class BattleNet(nn.Module):
    def __init__(self, num_monsters=2000, embed_dim=32):
        super(BattleNet, self).__init__()
        # 适度降低维度到 32，防止在样本少时严重过拟合
        self.monster_embedding = nn.Embedding(num_monsters, embed_dim)
        nn.init.normal_(self.monster_embedding.weight, std=0.05)

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 128),
            nn.LayerNorm(128),  # 核心修复：防止大数量带来的数值爆炸
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, left_ids, left_counts, right_ids, right_counts):
        # 核心修复：使用 log1p (即 log(1+x)) 对数量进行平滑。
        # 26 个阿咬不会产生 26 倍的战力，对数处理更符合真实战斗力的边际递减效应
        left_counts_smooth = torch.log1p(left_counts)
        right_counts_smooth = torch.log1p(right_counts)

        left_embeds = self.monster_embedding(left_ids)
        left_team = torch.sum(left_embeds * left_counts_smooth.unsqueeze(-1), dim=1)

        right_embeds = self.monster_embedding(right_ids)
        right_team = torch.sum(right_embeds * right_counts_smooth.unsqueeze(-1), dim=1)

        combined = torch.cat([left_team, right_team], dim=1)
        return self.classifier(combined)


class BattleTrainer:
    def __init__(self, model_path='battle_model.pth', id_map_path='monster_ids.json',
                 history_path='battle_history.json'):
        self.model_path = model_path
        self.id_map_path = id_map_path
        self.history_path = history_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.monster_to_id = self._load_json(self.id_map_path, default={"<PAD>": 0})
        self.history = self._load_json(self.history_path, default=[])  # 经验回放池

        self.model = BattleNet(num_monsters=2000).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        self.criterion = nn.BCELoss()

        if os.path.exists(self.model_path):
            try:
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                print("已加载现有模型权重。")
            except Exception as e:
                print(f"由于模型架构大升级，无法加载旧权重，将作为全新一代模型开始训练: {e}")

    def _load_json(self, path, default):
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    def _save_all(self):
        torch.save(self.model.state_dict(), self.model_path)
        with open(self.id_map_path, 'w', encoding='utf-8') as f:
            json.dump(self.monster_to_id, f, ensure_ascii=False)
        with open(self.history_path, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, ensure_ascii=False)

    def get_id(self, name):
        if not name or name is None: return 0
        if name not in self.monster_to_id:
            new_id = len(self.monster_to_id)
            self.monster_to_id[name] = new_id
            print(f"发现新怪物: {name}, 分配 ID: {new_id}")
        return self.monster_to_id[name]

    def _safe_float(self, val):
        try:
            if not val or str(val).strip() == "": return 1.0
            return float(val)
        except (ValueError, TypeError):
            return 1.0

    def train_step(self, match_data):
        """
        升级版：经验回放训练 (Experience Replay) + 对称数据增强
        """
        # 1. 把新打的一局加入回放池
        self.history.append(match_data)

        # --- 新增：自动生成对称镜像数据并加入回放池 ---
        mirrored_data = {
            'left': match_data['right'],
            'right': match_data['left'],
            'winner': 1 - match_data['winner']  # 巧妙的翻转：1-0=1, 1-1=0
        }
        self.history.append(mirrored_data)

        # 2. 从历史中随机抽取最多 64 局作为一批 (Batch) 进行训练
        batch_size = min(64, len(self.history))
        batch_data = random.sample(self.history, batch_size)

        l_ids_batch, l_nums_batch = [], []
        r_ids_batch, r_nums_batch = [], []
        y_batch = []

        for data in batch_data:
            l_ids = [self.get_id(m[0]) for m in data['left']] + [0] * (3 - len(data['left']))
            l_nums = [self._safe_float(m[1]) for m in data['left']] + [0.0] * (3 - len(data['left']))
            r_ids = [self.get_id(m[0]) for m in data['right']] + [0] * (3 - len(data['right']))
            r_nums = [self._safe_float(m[1]) for m in data['right']] + [0.0] * (3 - len(data['right']))
            label = 1.0 if data['winner'] == 0 else 0.0

            l_ids_batch.append(l_ids)
            l_nums_batch.append(l_nums)
            r_ids_batch.append(r_ids)
            r_nums_batch.append(r_nums)
            y_batch.append([label])

        # 转为 Tensor
        l_ids_t = torch.LongTensor(l_ids_batch).to(self.device)
        l_nums_t = torch.FloatTensor(l_nums_batch).to(self.device)
        r_ids_t = torch.LongTensor(r_ids_batch).to(self.device)
        r_nums_t = torch.FloatTensor(r_nums_batch).to(self.device)
        y_t = torch.FloatTensor(y_batch).to(self.device)

        self.model.train()
        last_loss = 0

        # 对这 64 局历史记录复习 3 遍
        for _ in range(3):
            self.optimizer.zero_grad()
            pred = self.model(l_ids_t, l_nums_t, r_ids_t, r_nums_t)
            loss = self.criterion(pred, y_t)
            loss.backward()
            self.optimizer.step()
            last_loss = loss.item()

        self._save_all()

        # 打印池子大小，让你知道 AI 已经积攒了多少局的经验
        print(f"回放池已更新: {len(self.history)} 局")
        return last_loss

    def predict_win_rate(self, left_team, right_team):
        self.model.eval()
        with torch.no_grad():
            l_ids = [self.get_id(m[0]) for m in left_team] + [0] * (3 - len(left_team))
            l_nums = [self._safe_float(m[1]) for m in left_team] + [0.0] * (3 - len(left_team))
            r_ids = [self.get_id(m[0]) for m in right_team] + [0] * (3 - len(right_team))
            r_nums = [self._safe_float(m[1]) for m in right_team] + [0.0] * (3 - len(right_team))

            l_ids_t = torch.LongTensor([l_ids]).to(self.device)
            l_nums_t = torch.FloatTensor([l_nums]).to(self.device)
            r_ids_t = torch.LongTensor([r_ids]).to(self.device)
            r_nums_t = torch.FloatTensor([r_nums]).to(self.device)

            prob = self.model(l_ids_t, l_nums_t, r_ids_t, r_nums_t)
            return prob.item()
