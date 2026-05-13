import csv
import os
import time
from pathlib import Path

import cv2
from maa.context import Context
from maa.controller import AdbController
from maa.pipeline import JOCR, JRecognitionType, JFeatureMatch, JTemplateMatch, JNeuralNetworkClassify
from maa.resource import Resource
from maa.tasker import Tasker
from maa.toolkit import Toolkit
import matplotlib.pyplot as plt

import json

from demo.model.BattleTrainer import BattleTrainer
from demo.model.EnemyVectorMatcher import EnemyVectorMatcher
from demo.model.NumberRecognizer import NumberRecognizer

# 敌人识别器
matcher = EnemyVectorMatcher(
    model_path=r'E:\ai-workspace\ArknightsClash\assets\resource\model\mobilenetv3_feature.onnx',
    target_dir=r'E:\ai-workspace\ArknightsClash\assets\resource\image\enemies',
)
# 数字识别器
recognizer = NumberRecognizer()
# 初始化训练器
trainer = BattleTrainer()


class ArknightsClash:
    # 用于装饰器注册
    resource = Resource()

    def __init__(self,
                 enemies_path,
                 device_name='雷电模拟器-1000-LDPlayer',
                 resource_path="assets/resource"
                 ):
        user_path = './'
        Toolkit.init_option(user_path)
        self.name = device_name
        self.resource_path = resource_path
        self.init_resource()
        self.controller = self.connection_LDPlayer()
        self.tasker = self.init_tasker()
        with open(enemies_path, 'r', encoding='utf-8') as f:
            data = f.read()
        # 将 json 字符串转换为 Python 对象
        self.enemies = eval(data)
        self.enemies_images = [f"enemies/{enemy['name']}.png" for enemy in self.enemies]
        self.labels = [str(enemy['sortId']) for enemy in self.enemies]

    def start(self):
        win_list = []
        index = 0
        while True:
            index += 1
            print(f'第{index}局')
            # 从返回的主页加入赛事
            self.click_box(self.text_find_box(expected=["加入赛事"], roi=(1052, 595, 227, 106)))
            print("加入赛事")
            box = self.text_find_box_one(expected=["加入赛事"], roi=(1052, 595, 227, 106))
            if box:
                self.click_box(box)
            # 选中30人的匹配模式
            self.click_box(self.text_find_box(expected=["竞猜对决"], roi=(245, 487, 144, 197)))
            print("选中30人的匹配模式")
            # 点击开始匹配
            self.click_box(self.image_find_box(template='target/开始匹配.png', roi=(1109, 443, 170, 276)))
            print("开始匹配")

            while True:
                # 数据采集
                # 首先判断对应是否进入了这个界面
                self.text_find_box(expected=['支持这边'])

                # 图像匹配
                result_list = self.image_find_enemy()
                # 整理数据格式给模型
                # result_list 前3个是左边，后3个是右边
                left_team = [(res['name'], res['num']) for res in result_list[:3] if res['name']]
                right_team = [(res['name'], res['num']) for res in result_list[3:] if res['name']]
                # 预测左边赢的概率
                win_rate = trainer.predict_win_rate(left_team, right_team)
                print(f"AI 预测左边胜率: {win_rate:.2%}")
                # --- 决策阶段 ---
                # 0 代表选左，1 代表选右
                if win_rate >= 0.5:
                    print("决策：支持左边")
                    self.controller.post_click(x=121, y=624)
                    my_choice = 0
                else:
                    print("决策：支持右边")
                    self.controller.post_click(x=1139, y=643)
                    my_choice = 1

                # 判断是否结束
                self.text_find_box(expected=["即将进入下一轮比赛", '即将观战下一轮比赛', '即将进入总结算'],
                                   roi=(233, 570, 818, 149))

                # --- 结果判定 ---
                # 修正逻辑：判断实际获胜的一方
                # 这里的 win 模板通常代表“玩家支持的一方胜利”
                # 开始毫秒
                start_time = time.time()
                is_support_win = bool(self.image_find_box_one(template=['target/win1.png', 'target/win2.png'],
                                                              roi=(76, 72, 98, 103)))
                # 等待一秒再进行判断防止出现同时错误判断的情况
                time.sleep(1)
                is_support_win = bool(self.image_find_box_one(template=['target/win1.png', 'target/win2.png'],
                                                              roi=(76, 72, 98, 103)) or is_support_win)
                # 结束毫秒
                print(f"胜利判断时间：{time.time() - start_time:.2f}ms")
                win_list.append(is_support_win)
                # 计算胜率并进行输出，最多存储50次数据，将最久的进行移除
                if len(win_list) > 100:
                    win_list.pop(0)
                # 过滤掉Rect对象，只保留布尔值
                filtered_win_list = [x for x in win_list if isinstance(x, bool)]
                if filtered_win_list:
                    win_rate = sum(filtered_win_list) / len(filtered_win_list)
                    print(
                        f"|| AI 预测胜率: {win_rate:.2%} 本次：{'成功' if is_support_win else '失败'} {sum(filtered_win_list)}/{len(filtered_win_list)} ||")
                if my_choice == 0:  # 玩家支持左边
                    is_left_win = is_support_win
                else:  # 玩家支持右边
                    is_left_win = not is_support_win

                if is_left_win:
                    print("本局结果：左边胜利")
                else:
                    print("本局结果：右边胜利")

                # 保存对局数据
                self.save_data(left_team, right_team, is_left_win)

                # --- 持续学习阶段 ---
                # 构造训练数据： winner=0 表示左赢，winner=1 表示右赢
                match_result = {
                    'left': left_team,
                    'right': right_team,
                    'winner': 0 if is_left_win else 1
                }

                # 调用训练接口，实时更新模型
                loss = trainer.train_step(match_result)
                print(f"模型学习完成，Loss: {loss:.4f}，数据已保存至 battle_model.pth")

                # 判断是否被淘汰
                if self.image_find_box_one(template=['target/out.png'], roi=(21, 116, 111, 108)):
                    print("被淘汰")
                    box = self.text_find_box_one(expected=["离开比赛"])
                    # 提前淘汰会直接结束
                    if box:
                        self.click_box(box)

                    # 判断是否到结算页面，到结算页面点击返回主页
                    print("返回主页前")
                    self.click_box(self.text_find_box(expected=["返回主页"]))
                    print("返回主页后")
                    break
                else:
                    # 如果进入了总结算那么就没有下一轮了
                    if self.text_find_box_one(expected=["即将进入总结算"],
                                              roi=(233, 570, 818, 149)):
                        self.click_box(self.text_find_box(expected=["返回主页"]))
                        time.sleep(1)
                        break
                    print("晋级下一轮")

    def find_LDPlayer(self, ):
        adb_devices = Toolkit.find_adb_devices()
        if not adb_devices:
            print("No ADB device found.")
            exit(1)
        # 筛选出雷电模拟器
        device = next((device for device in adb_devices if device.name == self.name), None)
        if not device:
            print(f"No LDPlayer device with name '{self.name}' found.")
            exit(1)
        return device

    def connection_LDPlayer(self):
        # 找到对应的模拟器
        device = self.find_LDPlayer()

        controller = AdbController(
            adb_path=device.adb_path,
            address=device.address,
            screencap_methods=device.screencap_methods,
            input_methods=device.input_methods,
            config=device.config,
        )

        # 建立控制器连接
        controller.post_connection().wait()
        return controller

    def init_resource(self):
        res_job = self.resource.post_bundle(self.resource_path)
        res_job.wait()

    def init_tasker(self):
        tasker = Tasker()

        tasker.bind(self.resource, self.controller)

        if not tasker.inited:
            print("Failed to init MAA.")
            exit()
        return tasker

    def text_find_box(self, expected, roi=(0, 0, 0, 0), threshold=0.6):
        while True:
            # 截取屏幕
            image = self.controller.post_screencap().wait().get()
            # 字符串查找
            result = self.tasker.post_recognition(
                reco_type=JRecognitionType.OCR,
                reco_param=JOCR(
                    expected=expected,
                    roi=roi,  # (0, 0, 0, 0)全屏搜索
                    threshold=threshold
                ),
                image=image
            ).wait().get()
            box = self.result_find_box(result)
            if box:
                return box

    def text_find_box_one(self, expected, roi=(0, 0, 0, 0), threshold=0.6):
        # 截取屏幕
        image = self.controller.post_screencap().wait().get()
        # 字符串查找
        result = self.tasker.post_recognition(
            reco_type=JRecognitionType.OCR,
            reco_param=JOCR(
                expected=expected,
                roi=roi,
                threshold=threshold
            ),
            image=image
        ).wait().get()
        return self.result_find_box(result)

    def image_find_box(self, template, roi=(0, 0, 0, 0)):
        while True:
            # 截取屏幕
            image = self.controller.post_screencap().wait().get()
            # 字符串查找
            result = self.tasker.post_recognition(
                reco_type=JRecognitionType.FeatureMatch,
                reco_param=JFeatureMatch(
                    template=template,
                    roi=roi,
                ),
                image=image
            ).wait().get()
            box = self.result_find_box(result)
            if box:
                return box

    def image_find_box_one(self, template, roi=(0, 0, 0, 0)):
        # 截取屏幕
        image = self.controller.post_screencap().wait().get()
        # 图片查找
        result = self.tasker.post_recognition(
            reco_type=JRecognitionType.FeatureMatch,
            reco_param=JFeatureMatch(
                template=template,
                roi=roi,
            ),
            image=image
        ).wait().get()
        return self.result_find_box(result)

    def image_find_enemy(self):
        time.sleep(1)
        # 截取屏幕
        image = self.controller.post_screencap().wait().get()
        roi_list = [
            # (327, 621, 52, 52),  # 左 1
            # (405, 621, 52, 52),  # 左 2
            # (488, 621, 52, 52),  # 左 3
            # (740, 621, 52, 52),  # 右 1
            # (818, 621, 52, 52),  # 右 2
            # (898, 621, 52, 52),  # 右 3
            (322, 616, 57, 57),  # 左 1
            (400, 616, 57, 57),  # 左 2
            (483, 616, 57, 57),  # 左 3
            (735, 616, 57, 57),  # 右 1
            (813, 616, 57, 57),  # 右 2
            (893, 616, 57, 57),  # 右 3
        ]
        result_list = []
        for i in range(len(roi_list)):
            # 图像截取
            roi_image = self.extract_roi_image(image, roi_list[i])
            # 图像识别
            name, score = matcher.match(roi_image)
            num = 0
            if score > 0.72:
                # plt.imshow(roi_image)
                # plt.show()
                print(f"成功识别怪物: {name}, 相似度: {score:.4f}")
                # 识别到了怪物后再进行数量识别
                node = self.resource.get_node_data(f'NumberOCR{i}')
                roi_image = self.extract_roi_image(image, node['recognition']['param']['roi'])
                num = recognizer.recognize(roi_image)
                print(f'识别结果：{num}')
                # 如果没有正确的识别结果就将图像显示出来
                # plt.imshow(roi_image)
                # plt.show()
            else:
                name = None
                print(f"未匹配到已知怪物, 最高相似度: {score:.4f}")

            result_list.append({
                'name': name,
                'num': num
            })
        print("敌人识别完成")
        return result_list

    def click_box(self, box):
        if not box:
            print("未传递有效的坐标信息")
            exit(1)
        self.controller.post_click(box[0], box[1]).wait()

    def result_find_box(self, result):
        if not result.node_id_list:
            print("任务创建失败")
            # 间隔 1s
            time.sleep(1)
            return None

        node_id = result.node_id_list[0]
        node_detail = self.tasker.get_node_detail(node_id)

        box = node_detail.recognition.box

        if not box:
            print(f"未找到匹配按钮:{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}", end='\r')
            # 间隔 1s
            time.sleep(1)
            return None
        return box

    def extract_roi_image(self, image, roi):
        """从完整截图中提取ROI区域图片

        Args:
            image: 完整截图 (numpy.ndarray)
            roi: ROI区域 (x, y, w, h)

        Returns:
            numpy.ndarray: ROI区域的图片
        """
        x, y, w, h = roi
        return image[y:y + h, x:x + w]

    def save_data(self, left_team, right_team, is_left_win, csv_filename="battle_dataset.csv"):
        """
        将对战数据实时追加到 CSV 文件中。
        :param left_team: 左边队伍列表 [(name, num), ...]
        :param right_team: 右边队伍列表 [(name, num), ...]
        :param is_left_win: 布尔值，左边是否胜利
        :param csv_filename: 保存的文件名
        """
        file_exists = os.path.exists(csv_filename)

        try:
            with open(csv_filename, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)

                # 如果文件是第一次创建，先写入表头
                if not file_exists:
                    writer.writerow([
                        'L1_Name', 'L1_Num', 'L2_Name', 'L2_Num', 'L3_Name', 'L3_Num',
                        'R1_Name', 'R1_Num', 'R2_Name', 'R2_Num', 'R3_Name', 'R3_Num',
                        'Winner'
                    ])

                # 构造当前行的数据
                row_data = []

                # 辅助函数：安全转换数字并填充
                def get_team_data(team):
                    data = []
                    for i in range(3):
                        if i < len(team):
                            name = team[i][0]
                            # 转换数量，如果 OCR 识别错误则默认为 1
                            try:
                                num = float(team[i][1]) if team[i][1] else 1.0
                            except (ValueError, TypeError):
                                num = 1.0
                            data.extend([name, num])
                        else:
                            data.extend(['', 0])
                    return data

                # 填充左右队伍数据
                row_data.extend(get_team_data(left_team))
                row_data.extend(get_team_data(right_team))

                # 追加胜负结果：0为左赢，1为右赢
                row_data.append(0 if is_left_win else 1)

                # 实时写入一行
                writer.writerow(row_data)

        except Exception as e:
            print(f"保存对战数据至 CSV 失败: {e}")


if __name__ == '__main__':
    arknights_clash = ArknightsClash(enemies_path=r'E:\ai-workspace\ArknightsClash\assets\resource\data\enemies.json',
                                     resource_path=r'E:\ai-workspace\ArknightsClash\assets\resource')
    arknights_clash.start()
