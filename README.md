# StackReg

**[下载 Windows x64 安装包（v0.1.0）](https://github.com/lvmt/StackReg/releases/download/v0.1.0/StackReg-0.1.0-Windows-x64-Setup.exe)**

![StackReg 逐张检查界面：模拟切片配准前后的双色叠加对比](docs/images/synthetic-registration.png)

*界面演示使用 7 张模拟切片。左图按质心对齐，右图为刚性配准后的同一对切片。绿色和品红色分别代表两张切片。*

Spatial transcripts 3D match software

StackReg 用于连续空间组学切片的配准、质控和三维预览。输入为包含空间坐标的 `.h5ad` 切片，支持检查相邻切片、手动修正、保存工程及导出对齐坐标。

## Windows 用户

1. 在本仓库的 **Releases** 中打开一个已发布版本，在 **Assets** 下载 `StackReg-版本号-Windows-x64-Setup.exe`。
2. 在 Windows 10 或 11 的 x64 电脑上运行安装包。安装到当前账户，支持离线安装，自带 Python、Qt 和 VTK。
3. 从开始菜单打开 **StackReg**，选择包含 `.h5ad` 的文件夹，核对切片顺序、空间坐标键和输出目录，然后点击「开始配准」。
4. 在切片叠加和虚拟切面中检查结果。保存的 `.stackreg` 工程可用于继续编辑；导出的 `.h5ad` 默认将对齐坐标放在 `obsm["spatial_aligned"]` 中。

如需校验下载，可将 `Get-FileHash .\StackReg-版本号-Windows-x64-Setup.exe -Algorithm SHA256` 的结果与同一 Release 的 `.sha256` 文件比较。卸载入口位于 Windows 的「已安装的应用」。

## 从源码运行

在 Python 环境中执行 `python -m pip install -r requirements.txt`，再运行 `python -m stackreg`。命令行入口为 `python -m stackreg --help`。源码模式的交互式 3D 预览还需要安装 `vtk`。

## 发布 Windows 版本

- **已有安装包**：在 GitHub 新建 Release，将本地 `dist/` 下同一版本的安装程序和 `.exe.sha256` 一起上传到 Assets，然后发布。GitHub 的「Download ZIP」只包含源码。
- **自动构建**：仓库启用 GitHub Actions 后，可在 **Actions → Windows installer → Run workflow** 生成测试构建。推送与 `stackreg/__init__.py` 版本一致的新标签（例如 `v0.1.0`）会触发构建和安装验证，成功后生成带安装包和校验文件的 Release 草稿。维护者检查后点击 **Publish release**。选择这条路径时让工作流创建该标签的 Release。
- **本地构建**：使用 64 位 Windows、Python 3.11 或更新版本、`uv`、Inno Setup 6 和 Visual Studio 2022 C++ x64 构建工具。在仓库根目录运行 `python packaging/windows/build.py`。编译器装在其他位置时传入 `--iscc "路径\ISCC.exe"`。构建时需要联网下载经过校验的依赖。
- **本地验收**：在尚未安装 StackReg 的 Windows 测试账户运行 `python packaging/windows/verify_install.py`。它会静默安装到临时目录，检查界面和 3D 依赖，用合成切片配准、导出并重新打开工程，最后卸载。

发布流程仅打包应用源码、锁定的运行依赖和随附声明。本地研究数据、分析结果和测试缓存不会进入安装包。Windows 安装版的 Qt 绑定为 PySide6。第三方组件声明位于安装目录的 `THIRD-PARTY.txt`。
