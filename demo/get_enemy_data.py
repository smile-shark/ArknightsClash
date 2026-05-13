import requests
import hashlib
import os

# 进行图片下载
def main():
    # 读取 json 文件
    with open(r'E:\ai-workspace\ArknightsClash\assets\resource\data\enemies.json', 'r',encoding='utf-8') as f:
        data = f.read()
    # 将 json 字符串转换为 Python 对象
    enemies = eval(data)
    for enemy in enemies:
        # 构建原始文件名
        original_name = f"头像_敌人_{enemy['enemyLink']}.png"
        # 使用MD5加密小写32位
        md5_hash = hashlib.md5(original_name.encode('utf-8')).hexdigest().lower()
        # 构建图片路径
        image_url = f"https://media.prts.wiki/{md5_hash[0]}/{md5_hash[0:2]}/{original_name}"
        # 下载图片
        response = requests.get(image_url)
        if response.status_code == 200:
            # 保存到指定文件夹
            output_dir = r'E:\ai-workspace\ArknightsClash\assets\resource\image\enemies'
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{enemy['name']}.png")
            with open(file_path, 'wb') as f:
                f.write(response.content)
            print(f"已下载: {file_path}")
        else:
            print(f"下载失败: {image_url}")


if __name__ == '__main__':
    main()
