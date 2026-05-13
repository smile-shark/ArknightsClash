import csv
import os
import random
import json

from demo.model.BattleTrainer import BattleTrainer


def restore_from_csv(csv_filename="battle_dataset.csv", epochs=8, val_split=0.15):
    """
    从 CSV 文件中读取历史对战数据，预训练模型并同步更新经验回放池
    """
    if not os.path.exists(csv_filename):
        print(f"未找到数据文件: {csv_filename}")
        return

    trainer = BattleTrainer()
    # 强制清空当前 trainer 的内存池，准备从 CSV 注入
    trainer.history = []

    print(f"开始从 {csv_filename} 加载数据...")

    all_matches = []
    with open(csv_filename, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            left_team = []
            for i in range(1, 4):
                name = row.get(f'L{i}_Name', '')
                num = row.get(f'L{i}_Num', 0)
                if name: left_team.append((name, float(num)))

            right_team = []
            for i in range(1, 4):
                name = row.get(f'R{i}_Name', '')
                num = row.get(f'R{i}_Num', 0)
                if name: right_team.append((name, float(num)))

            winner = int(row.get('Winner', 0))
            if len(left_team) == 0 and len(right_team) == 0:
                continue

            all_matches.append({
                'left': left_team,
                'right': right_team,
                'winner': winner
            })

    if not all_matches:
        print("CSV 文件中没有有效数据。")
        return

    # 划分数据集
    random.shuffle(all_matches)
    val_size = int(len(all_matches) * val_split)
    val_data = all_matches[:val_size] if val_size > 0 else []
    train_data = all_matches[val_size:]

    print(f"训练集: {len(train_data)} | 验证集: {len(val_data)}")

    # 3. 开始循环预训练
    for epoch in range(epochs):
        total_loss = 0
        random.shuffle(train_data)

        for match in train_data:
            # 注意：这里的 train_step 会自动做镜像增强并将数据加入 trainer.history
            loss = trainer.train_step(match)
            total_loss += loss

        # 验证逻辑
        correct = 0
        if val_data:
            for m in val_data:
                wr = trainer.predict_win_rate(m['left'], m['right'])
                if (0 if wr >= 0.5 else 1) == m['winner']:
                    correct += 1
            print(
                f"Epoch [{epoch + 1}/{epochs}] Loss: {total_loss / len(train_data):.4f} | 泛化胜率: {correct / len(val_data):.2%}")

    # --- 关键改进：同步保存回放池 ---
    # 限制回放池大小（比如保留最近 1000 条数据增强样本），防止 json 过大
    max_history = 1000
    if len(trainer.history) > max_history:
        trainer.history = trainer.history[-max_history:]

    # 手动触发一次保存，确保 main_logic.py 启动时能读到这些经验
    history_path = "battle_history.json"
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(trainer.history, f, ensure_ascii=False, indent=2)

    print(f"--- 预训练完成 ---")
    print(f"模型已保存至 battle_model.pth")
    print(f"回放池已同步至 {history_path} (包含镜像增强共 {len(trainer.history)} 条经验)")


if __name__ == "__main__":
    restore_from_csv(epochs=5)
