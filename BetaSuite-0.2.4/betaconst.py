from pathlib import Path


PROJECT_PATH = Path(__file__).resolve().parent.parent

picture_saved_box_version = 5
NEVERMORE_VERSIONS = ('v2', 'v11')

picture_path_uncensored = str(PROJECT_PATH / 'uncensored_pics')
picture_path_censored   = str(PROJECT_PATH / 'censored_pics')

video_path_uncensored = str(PROJECT_PATH / 'uncensored_vids')
video_path_censored   = str(PROJECT_PATH / 'censored_vids')

# Official Nevermore big/huge class order and RGB colors for debug overlays.
classes = [
    ('person', (70, 130, 180)),
    ('face', (139, 69, 19)),
    ('female_breast_exposed', (0, 0, 139)),
    ('female_breast_covered', (30, 144, 255)),
    ('male_breast_exposed', (255, 165, 0)),
    ('male_breast_covered', (184, 134, 11)),
    ('nipple_exposed', (205, 92, 92)),
    ('penis_exposed', (30, 144, 255)),
    ('penis_covered', (0, 139, 139)),
    ('vagina_exposed', (255, 0, 0)),
    ('vagina_covered', (47, 79, 79)),
    ('buttocks_exposed', (0, 100, 0)),
    ('buttocks_covered', (240, 230, 140)),
    ('foot_exposed', (199, 21, 133)),
    ('foot_covered', (0, 250, 154)),
]
