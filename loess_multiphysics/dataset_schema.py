# -*- coding: utf-8 -*-
"""Column / folder / file names of the published NCDC dataset (CC BY 4.0).

The dataset ships with Chinese-language names. They are data identifiers,
not comments: they must stay in Chinese so the loaders can read the files
as delivered. The loaders reference these names as string literals.
"""
# column names
TS = "上报时间"                 # report timestamp (CSV files)
TIME = "时间"                   # time column (xlsx files)
RAIN = "雨量(mm)"              # rainfall (mm)
PWP = "孔隙水压力"           # pore-water pressure (column prefix)
TILT_X = "倾角-X(°)"            # tilt X (deg)
TILT_Y = "倾角-Y(°)"            # tilt Y (deg)
MOIST = "水分含量"             # soil moisture (column prefix)
LASER_DISP = "激光位移(m)"       # laser displacement (m)
LASER_LEVEL = "激光液位(mm)"     # laser water level (mm)

# folders / files under data/
DIR_MET = "气象站"              # weather station
DIR_SLIDE = "滑坡"               # slide logger
DIR_SOIL = "水体"               # water-body / soil profile
DIR_LEVEL = "液位"               # water level
XJ_XLSX = "2023年7月-2024年10月.xlsx"
TS_MET_XLSX = "气象站2024年10月-2025年10月.xlsx"
TS_SLIDE_XLSX = "滑坡2024年10月-2025年10月.xlsx"
TS_LEVEL_XLSX = "液位2024年10月-2025年10月.xlsx"
