import sys
print (sys.version)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import requests
#Both SP and MAC csv files data start on line 3 (counting from 0, excluding title)

#IMPORTANT############## STANDARDISE THE COLUMN HEADERS IN THE CSV TO MAKE IT EASIER TO WRITE

SP_Air = pd.read_csv('stoppingpower/stoppingpowerAir.csv')
#print(stoppingpowerAir)
MAC_Air = pd.read_csv('mattenuationcoef/mattenuationcoefAir.csv')
#print(mattenuationcoefAir)

SP_Adipose = pd.read_csv('stoppingpower/stoppingpowerAdipose.csv')
MAC_Adipose = pd.read_csv('mattenuationcoef/mattenuationcoefAdipose.csv')
#SP_Adipose is based on IRCU-44, MAC_Adipose is based on ICRP, slight differences in composition and density

SP_Blood = pd.read_csv('stoppingpower/stoppingpowerBlood.csv')
MAC_Blood = pd.read_csv('mattenuationcoef/mattenuationcoefBlood.csv')

SP_Brain = pd.read_csv('stoppingpower/stoppingpowerBrain.csv')
MAC_Brain = pd.read_csv('mattenuationcoef/mattenuationcoefBrain.csv')

SP_Bone = pd.read_csv('stoppingpower/stoppingpowerBone.csv') #ICRP BOTH ARE CORTICAL
MAC_Bone = pd.read_csv('mattenuationcoef/mattenuationcoefBone.csv') #ICRU-44

SP_Lung = pd.read_csv('stoppingpower/stoppingpowerLung.csv')
MAC_Lung = pd.read_csv('mattenuationcoef/mattenuationcoefLung.csv')

SP_SkMuscle = pd.read_csv('stoppingpower/stoppingpowerSkMuscle.csv')
MAC_SkMuscle = pd.read_csv('mattenuationcoef/mattenuationcoefSkMuscle.csv')

SP_Tissue = pd.read_csv('stoppingpower/stoppingpowerTissue.csv')
MAC_Tissue = pd.read_csv('mattenuationcoef/mattenuationcoefTissue.csv')

SP_Testis = pd.read_csv('stoppingpower/stoppingpowerTestis.csv')
MAC_Testis = pd.read_csv('mattenuationcoef/mattenuationcoefTestis.csv')

SP_Skin = pd.read_csv('stoppingpower/stoppingpowerSkin.csv')

MAC_Breast = pd.read_csv('mattenuationcoef/mattenuationcoefBreast.csv')

MAC_Ovary = pd.read_csv('mattenuationcoef/mattenuationcoefOvary.csv')


#density in g/cm^3
MaterialDB = {
    0: {"name": "Air",
        "density": 0.001205,
        "StoppingPower" : SP_Air,
        "MAC" : MAC_Air,
    },
    1: {"name": "Adipose Tissue",
        "density" : 0.95,
        "StoppingPower" : SP_Adipose,
        "MAC" : MAC_Adipose,
    },
    2: {"name" :"Bone",
        "density" : 1.92,
        "StoppingPower" : SP_Bone, 
        "MAC" : MAC_Bone,
    },
    3: {"name" : "Blood",
        "density" : 1.06,
        "StoppingPower" : SP_Blood,
        "MAC" : MAC_Blood,
    },
    4: {"name" : "Brain",
        "density" : 1.04,
        "StoppingPower" : SP_Brain,
        "MAC" : MAC_Brain,
    },
    5: {"name" : "Breast",
        "density" : 1.02,
        "MAC" : MAC_Breast,
    },
    6: {"name" : "Lung",
        "density" : 1.05,
        "StoppingPower" : SP_Lung,
        "MAC" : MAC_Lung,
    },
    7: {"name" : "Skeletal Muscle",
        "density" : 1.05,
        "StoppingPower" : SP_SkMuscle,
        "MAC" : MAC_SkMuscle,
    },
    8: {"name" : "Tissue",
        "density" : 1.06,
        "StoppingPower" : SP_Tissue,
        "MAC" : MAC_Tissue,
    },
    9: {"name" : "Ovary",
        "density" : 1.05,
        "MAC" : MAC_Ovary
    },
    10: {"name" : "Testis",
        "density" : 1.04,
        "StoppingPower" : SP_Testis,
        "MAC" : MAC_Testis
    },
    11: {"name" : "Skin",
        "density" : 1.1,
        "StoppingPower" :  SP_Skin
    },
    }

#print (MaterialDB [0])


### Make the grid interactable, click and drag to section off areas for specific tissue types. 



def SP_Lookup (material_id: int, SelectEnergy: float):
    SP_DF = MaterialDB[material_id]["StoppingPower"]
    energies = SP_DF["KineticEnergy"].to_numpy(dtype=float)


    CSP = float(np.interp(SelectEnergy, energies, SP_DF["CSP"].to_numpy(dtype=float)))
    RSP = float(np.interp(SelectEnergy, energies, SP_DF["RSP"].to_numpy(dtype=float)))
    return CSP, RSP

def MAC_Lookup(material_id: int, SelectEnergy: float):
    MAC_DF = MaterialDB[material_id]["MAC"]

    energy_num = pd.to_numeric(MAC_DF["Energy"], errors="coerce")
    mac_num = pd.to_numeric(MAC_DF["MAC"], errors="coerce")
    meac_num = pd.to_numeric(MAC_DF["MEAC"], errors="coerce")

    valid = energy_num.notna() & mac_num.notna() & meac_num.notna()

    energies = energy_num[valid].to_numpy(dtype=float)
    mac_vals = mac_num[valid].to_numpy(dtype=float)
    meac_vals = meac_num[valid].to_numpy(dtype=float)

    MAC = float(np.interp(SelectEnergy, energies, mac_vals))
    MEAC = float(np.interp(SelectEnergy, energies, meac_vals))
    return MAC, MEAC


