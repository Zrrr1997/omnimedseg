from omnimedseg.converters.utils_amos import convert_amos


def convert_amos_mri():
    convert_amos('AMOS_MRI', 'MRI', mri=True)
