import os

src_lbl = r'D:\Kilig\PycharmProjects\PythonProject23\data\test\labels'
dst_lbl = r'D:\Kilig\PycharmProjects\PythonProject23\data\data\labels\test'
src_img = r'D:\Kilig\PycharmProjects\PythonProject23\data\test\images'

src = sorted(os.listdir(src_lbl))
dst = sorted(os.listdir(dst_lbl))
src_imgs = sorted(os.listdir(src_img))

src_set = set(src)
dst_set = set(dst)

print(f"源 test/labels: {len(src)} 个")
print(f"目标 data/labels/test: {len(dst)} 个")
print(f"同名: {len(src_set & dst_set)}")
print(f"源有目标无: {len(src_set - dst_set)}")
print(f"目标有源无: {len(dst_set - src_set)}")

# 区分 .txt 和 .cache
src_txt = [f for f in src if f.endswith('.txt')]
dst_txt = [f for f in dst if f.endswith('.txt')]
dst_cache = [f for f in dst if f.endswith('.cache')]

print(f"\n源中 txt 标注: {len(src_txt)}")
print(f"目标中 txt 标注: {len(dst_txt)}")
print(f"目标中 .cache 文件: {len(dst_cache)} 个 -> {[f for f in dst if f.endswith('.cache')]}")

# 图片 vs 标注对应关系
src_img_stems = set(os.path.splitext(f)[0] for f in src_imgs)
src_lbl_stems = set(os.path.splitext(f)[0] for f in src_txt)
print(f"\n源图片（去后缀）: {len(src_img_stems)}")
print(f"源标注（去后缀）: {len(src_lbl_stems)}")
extra_lbl = src_lbl_stems - src_img_stems
extra_img = src_img_stems - src_lbl_stems
print(f"多余标注（有标注无图片）: {len(extra_lbl)} -> {sorted(extra_lbl)[:5] if extra_lbl else '无'}")
print(f"无标注图片: {len(extra_img)} -> {sorted(extra_img)[:5] if extra_img else '无'}")
