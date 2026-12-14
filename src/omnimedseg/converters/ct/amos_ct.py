from omnimedseg.converters.utils_amos import convert_amos


def convert_amos_ct():
    convert_amos('AMOS_CT', 'CT', mri=False)
