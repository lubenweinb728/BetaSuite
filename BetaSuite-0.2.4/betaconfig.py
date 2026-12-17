# 1：优先使用核显。检测器同档优先 FP16，眼部模型使用 FP32；两者分别回退至 OpenVINO CPU、ONNX Runtime CPU。
# 0：跳过核显，直接使用 CPU 回退链，同档优先 FP32。
gpu_enabled = 1

# 优先模型版本：'v2' 或 'v11'。优先版本无方形权重时使用另一个版本。
# 同版本按 huge > big > medium > small 选择。
preferred_model_version = 'v2'

##################################################################
#每秒抽样检测次数
video_censor_fps = 5

###################################################################
###### 屏蔽设置

#反转模式。0为正常模式，1为反转模式。反转模式选中部分不会打码，其余部分全图打码。
reverse_mode = 1

### 类型选择
### 删除类别前面的 # 为选中，添加 # 为未选中
items_to_censor = [
    #'person',
    'face',
    #'female_breast_exposed',
    #'female_breast_covered',
    #'male_breast_exposed',
    #'male_breast_covered',
    #'penis_exposed',
    #'penis_covered',
    #'vagina_exposed',
    #'vagina_covered',
    #'buttocks_exposed',
    #'buttocks_covered',
    'foot_exposed',
    'foot_covered',
    #'nipple_exposed',  # 仅 big / huge 生效，其他档位自动忽略
]

# censor style: whether the default censor should be black bars, pixelate, or blur.  Uncomment
# one of the below (by removing the #).
# you can override these per item below in Item Overrides
#default_censor_style = [ 'bar', (0,0,0) ] # second item is the color of the bar, in RGB code 
#default_censor_style = [ 'blur', 10 ] # second item is how aggressive a blur.  20 is a reasonable number.  Higher is more blurry.
default_censor_style = [ 'pixel', 2 ] # second item is the how much to pixelate.  Higher is more censored.  10 means that a 200x400 pixel region is pixelated to 20x40 pixels.

#默认打码区域形状选择：rectangle（矩形）or circle（圆形）
default_shape_style = 'rectangle'

# 全局候选置信度阈值。低分检测框在写入缓存前被丢弃。
# 类别阈值低于此值时，需手动调低全局阈值才能保留这些候选框。
global_min_prob = 0.20

# 默认类别置信度阈值，应用于通过全局初筛的候选框。
default_min_prob = 0.4     #0.50 means 50% certainty

# area_safety: do we want to censor a safety region around the identified region
# note that in the overrides below, this can be set independently for width and height
default_area_safety = 0.1 # i.e., 0.2 means add 20% to width and 20% to height

# time_safety: how long before and after the identification do we want to censor?
default_time_safety = 0.4 #i.e., 0.3 means 0.2 seconds before and 0.2 seconds after

# Item Overrides: to override any of the above defaults for a specific item
item_overrides = {
        #example:
        #'vagina_exposed': {'censor_style': [ 'pixel', 10 ], shape:rotundity, 'min_prob': 0.40, 'width_area_safety': 0.3, 'height_area_safety': 0.1, 'time_safety': 0.6, 'shape_style': 'circle' },

        'vagina_exposed':  {'width_area_safety': 0.4, 'height_area_safety': 0.4 },
        'female_breast_exposed': {'width_area_safety': 0.4 },
        'female_breast_covered': {'width_area_safety': 0.4 },
        'face': {'min_prob': 0.5, 'shape_style': 'circle', 'width_area_safety': 0.1, 'height_area_safety': 0.2 },
        'foot_exposed': {'min_prob': 0.2, 'censor_style': [ 'pixel', 10 ] },
        'foot_covered': {'min_prob': 0.25, 'censor_style': [ 'pixel', 10 ] },

}

#眼部打码（开关，颜色）
eyes_bar = [ 'on', ( 0,0,0 ) ]

#是否开启边缘框。第二项为框颜色rgb，第三项为宽度。
enable_area_bar = ['off', (255,0,0), 3]  # 状态、RGB颜色、线宽

################################################
# 1：打码文件保存成功后自动归档原图或原视频；0：保留在输入目录。
# 原图移至 pic_scensored，原视频移至 vid_scensored。
input_auto_move = 0

###################################################################
#### Miscellaneous

# this determines how various censor styles deal with overlap
# You probably don't need to change this
censor_overlap_strategy = {
        'blur': 'single-pass',
        'bar': 'none',
        'pixel': 'single-pass',
        'debug': 'none',
        }

censor_overlap_rate = 0.3

# this determines how pixel and blur censors 
# "scale" with image size.  'feature' is recommended
censor_scale_strategy = 'feature' # scales N->1 by min feature dimension, with a 100 base (so a 200x400 feature would be 2N->1)
#censor_scale_strategy = 'image' # scales N->1 by max image dimension, with 1000 base (so a 2000x1200 image would be 2N->1)
#censor_scale_strategy = 'none' # uses N -> 1 reduction

### Debug 模式
debug_mode = 0
#debug_mode = 1 # just show debug information
#debug_mode = 3 # also save debug info to BetaSuite folder

### 开启水印
#enable_betasuite_watermark = True
enable_betasuite_watermark = False
#水印内容。
watermark_text = "made by telegram" #暂不支持中文
#水印颜色（RGB）
watermark_text_color = (0,0,0)
