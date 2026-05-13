# 使用 pip 安装 maafw：python -m pip install maafw
from maa.event_sink import EventSink
from maa.tasker import Tasker
from maa.toolkit import Toolkit
from maa.context import Context, ContextEventSink
from maa.resource import Resource
from maa.controller import (
    AdbController,
    Win32Controller,
    MaaWin32ScreencapMethodEnum,
    MaaWin32InputMethodEnum,
)
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition


# 用于装饰器注册
resource = Resource()


def main():
    user_path = "./"
    Toolkit.init_option(user_path)

    ### ADB 控制器配置 ###

    # 如果找不到设备，请尝试以管理员权限运行
    adb_devices = Toolkit.find_adb_devices()
    if not adb_devices:
        print("No ADB device found.")
        exit()

    # 示例：直接使用第一个设备
    device = adb_devices[0]
    controller = AdbController(
        adb_path=device.adb_path,
        address=device.address,
        screencap_methods=device.screencap_methods,
        input_methods=device.input_methods,
        config=device.config,
    )

    ### Win32 窗口控制器配置 ###

    all_windows = Toolkit.find_desktop_windows()
    if not all_windows:
        print("No window found.")
        exit()
    # 如果无法控制窗口，请尝试以管理员权限运行
    # 或使用其他截图/输入方式
    controller = Win32Controller(
        hwnd=all_windows[0].hwnd,  # 示例：直接使用第一个窗口
        screencap_method=MaaWin32ScreencapMethodEnum.FramePool,
        mouse_method=MaaWin32InputMethodEnum.PostMessage,
        keyboard_method=MaaWin32InputMethodEnum.PostMessage,
    )

    controller.post_connection().wait()

    # 截取屏幕
    image = controller.post_screencap().wait().get()
    # 对截图进行后续处理
    # ...

    # 同步点击（等待操作完成）
    controller.post_click(100, 200).wait()
    # 异步点击（不等待操作完成）
    click_job = controller.post_click(100, 200)
    # 执行其他操作
    # ...
    click_job.wait()  # 等待异步任务完成

    controller.post_input_text("Hello MAA!").wait()

    # 加载资源以进行识别和操作

    resource_path = "sample/resource"
    res_job = resource.post_bundle(resource_path)
    res_job.wait()

    tasker = Tasker()
    tasker.bind(resource, controller)

    if not tasker.inited:
        print("Failed to init MAA.")
        exit()

    # 仅作示例，可在 JSON 配置文件中使用
    pipeline_override = {
        "MyCustomEntry": {"action": "custom", "custom_action": "MyCustomAction"},
    }

    # 另一种注册方式
    # resource.register_custom_recognition("My_Recongition", MyRecongition())
    # resource.register_custom_action("My_CustomAction", MyCustomAction())

    task_detail = tasker.post_task("MyCustomEntry", pipeline_override).wait().get()
    # 对 task_detail 进行后续处理

    tasker.controller.post_screencap().wait()


# 通过装饰器自动注册自定义识别器，也可手动调用 `resource.register_custom_recognition`
@resource.custom_recognition("MyRecongition")
class MyRecongition(CustomRecognition):

    def analyze(
            self,
            context,
            argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        reco_detail = context.run_recognition(
            "MyCustomOCR",
            argv.image,
            pipeline_override={
                "MyCustomOCR": {"recognition": "OCR", "roi": [100, 100, 200, 300]}
            },
        )

        new_image = context.tasker.controller.post_screencap().wait().get()

        # 异步点击，不等待操作完成
        click_job = context.tasker.controller.post_click(10, 20)

        # context 是引用类型，会覆盖整个任务的处理流水线
        context.override_pipeline({"MyCustomOCR": {"roi": [1, 1, 114, 514]}})
        # 执行自定义识别逻辑
        # context.run_recognition ...

        # 在原子操作完成后检查是否需要停止，并立即返回
        if context.tasker.stopping:
            return CustomRecognition.AnalyzeResult(
                box=(0, 0, 0, 0), detail="Task Stopped"
            )

        # 等待点击操作完成
        click_job.wait()

        # 创建新的 context 实例，仅覆盖自身的流水线配置
        new_context = context.clone()
        new_context.override_pipeline({"MyCustomOCR": {"roi": [100, 200, 300, 400]}})
        reco_detail = new_context.run_recognition("MyCustomOCR", argv.image)
        if reco_detail and reco_detail.hit:
            # 从识别结果中提取所需信息
            box = reco_detail.best_result.box
            context.tasker.controller.post_click(box[0], box[1]).wait()

        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 100, 100), detail="Hello World!"
        )


class MyContextEventSink(ContextEventSink):
    def on_node_next_list(
            self,
            context: "Context",
            noti_type: EventSink.NotificationType,
            detail: ContextEventSink.NodeNextListDetail,
    ):
        pass

    def on_node_recognition(
            self,
            context: "Context",
            noti_type: EventSink.NotificationType,
            detail: ContextEventSink.NodeRecognitionDetail,
    ):
        pass

    def on_node_action(
            self,
            context: "Context",
            noti_type: EventSink.NotificationType,
            detail: ContextEventSink.NodeActionDetail,
    ):
        pass


# 通过装饰器自动注册自定义操作，也可手动调用 `resource.register_custom_action`
@resource.custom_action("MyCustomAction")
class MyCustomAction(CustomAction):

    def run(
            self,
            context: Context,
            argv: CustomAction.RunArg,
    ) -> bool:
        """
        :param argv: 运行时参数
        :param context: 运行上下文
        :return: 是否执行成功。-参考流水线协议 `on_error`
        """
        print("MyCustomAction is running!")
        return True


if __name__ == "__main__":
    main()
