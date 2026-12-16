# HEIC 资料图自动处理

手机拍的资料/合同/证件照片，一张或一批丢进来，自动变成**正的、干净的、小于 1MB 的 JPG**。

不用上传、不联网，全程在自己电脑上处理。

> 仓库地址：<https://github.com/393931936DWJ/heic-doc-auto>（MIT 开源，可自由取用/改动）

---

## 它帮你做的 8 件事

| 步骤 | 说明 |
|---|---|
| HEIC 解码 | iPhone 默认的 .heic / .heif 直接读，不用先转格式 |
| EXIF 摆正 | 按拍摄记录自动转正，横拍竖拍都不会躺倒 |
| 透视校正 | 斜着拍、歪着放，自动找到纸张四个角，拉成正面矩形 |
| 自动旋转 | 识别文字朝向，图躺倒了自动转 90°/180° |
| 自动翻转 | 处理图片被镜像的情况（EXIF 镜像标记 + 识别兜底） |
| 切边 | 切掉纸张外侧的桌面、黑边、阴影窄带 |
| 居中 | 可输出到统一画布（A4 / 正方形 / 16:9），内容居中、四周留白 |
| 转 JPG + 压体积 | 输出 JPG，质量自适应，**保证 ≤ 1MB**；实在压不下去才降分辨率 |

---

## 怎么用（Windows）

1. 装 Python 3.9+（[python.org](https://www.python.org/downloads/)，安装时勾选 **Add Python to PATH**）
2. 双击 **`一键运行.bat`**，第一次会自动装依赖
3. 按提示把图片文件夹路径粘进去，回车

输出在 `原文件夹/output_jpg/` 里。

也可以把文件夹直接**拖到 `一键运行.bat` 图标上**，一步处理完。

### 命令行用法

```bash
python heic_doc_auto.py D:\资料\2026合同                # 处理整个文件夹
python heic_doc_auto.py D:\照片 -o D:\成品 --max-size 0.8
python heic_doc_auto.py D:\照片 --canvas a4 --margin 0.03
python heic_doc_auto.py D:\照片 --trim-mode white        # 连纸张白边一起切
```

---

## 参数

| 参数 | 默认 | 作用 |
|---|---|---|
| `-o / --out` | 输入目录/output_jpg | 输出目录 |
| `--max-size` | `1.0` | 单张体积上限，单位 MB |
| `--canvas` | `none` | 居中画布：`none` / `a4` / `a4-l` / `square` / `16:9` |
| `--margin` | `0` | 画布留白比例，`0.03` = 3% |
| `--rotate` | `-1` | `-1` 自动；也可强制 `0/90/180/270` |
| `--flip` | `auto` | `auto` / `h` 左右 / `v` 上下 / `none` |
| `--trim-mode` | `edge` | `edge` 只切外侧异色边（安全）/ `white` 连白边一起切 / `off` 不切 |
| `--trim-tol` | `22` | 切边灵敏度，越大切得越多 |
| `--no-perspective` | — | 关掉透视校正 |
| `--no-rotate` | — | 关掉自动旋转 |
| `--no-flip` | — | 关掉自动翻转 |
| `--quiet` | — | 少打印 |

---

## 关于体积

`--max-size 1.0` 是**硬上限**：脚本先二分调 JPEG 质量（95 → 30），仍超标才按 85% 逐步降分辨率，直到装进 1MB。
输出日志会写明用了多少质量、有没有降分辨率：

```
✓ 资料扫描_01.jpg  [1600×2000 → 1185×1638]  116 KB
   按EXIF摆正 → 透视校正 → JPG q=95
```

---

## 关于方向判断（重要）

- **有文字的资料图**：调用 `tesseract` 的版面分析（OSD），四个方向都能准确转正。
- **没有装 tesseract**：退回"版式分析"，判断横排/竖排，再用"标题在上、字号最大"的特征校正倒立。资料、单据、公文这类有标题的版面基本能转对。
- 想要 100% 准确，装一下 tesseract 即可（可选，不是必需）：
  - Windows：<https://github.com/UB-Mannheim/tesseract/wiki> 下载安装包，装完把安装目录加进 PATH
  - 需要 `osd.traineddata`（默认安装自带）

方向不对时，用 `--rotate 0/90/180/270` 强制指定；翻转不对时用 `--flip none`。

---

## 常见问题

**HEIC 读不出来**
`pip install pillow-heif`。已经在一键运行里自动装。

**切得太狠 / 切掉了正文**
把 `--trim-mode` 从 `white` 改回 `edge`（默认）。`white` 会切纸张本身的白边，正文贴边的版面容易误伤。

**图片没被拉正**
纸张和桌面颜色太接近时会检测不到四角。换一张背景对比明显的照片重拍，或手动用 `--rotate` 校正。

**体积还是超过 1MB**
检查是不是传了 `--max-size` 更大的值。脚本对单张会一直降到 400px 短边为止，正常资料图不会超标。

---

## 依赖

| 包 | 用途 |
|---|---|
| `pillow` | 图像读写、EXIF、JPG 编码 |
| `pillow-heif` | HEIC/HEIF 解码 |
| `opencv-python-headless` | 四角检测、透视变换、切边 |
| `numpy` | 数值计算 |
| `tesseract`（可选） | 文字方向识别 |

---

## 许可

MIT
