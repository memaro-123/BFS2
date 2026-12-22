# Rig hypothesis diff report

rigs_dir: C:\Users\andre\ai slop\rigs_from_user

## gain: CONFIRMED
- files: gain_min.json -> gain_max.json
- changed fields exactly match hypothesis: ['embedded:bias.preamp.params[13]', 'sigPath:AmpHead.param[0]']
  - [primary] embedded:bias.preamp.params[13] (raw embedded[0].ampData.sigPath.blocks.items[0].params[13].value): 0 -> 1
  - [primary] sigPath:AmpHead.param[0] (raw sigPath[1].param[0].value): 0 -> 1

## cabmic: CONFIRMED
- files: cabmic_min.json -> cabmic_max.json
- changed fields exactly match hypothesis: ['sigPath:AmpCab.param[7]']
  - [primary] sigPath:AmpCab.param[7] (raw sigPath[2].param[7].value): 0 -> 1

## drive: CONFIRMED
- files: bank2_drive_off.json -> bank2_drive_on.json
- drive inserts exactly one known pedal module: FX2.TS9 at sigPath position 1; amp/cab modules unchanged in order
  - [primary] sigPath:AmpHead.AmpType (raw sigPath[1].AmpType): 'AmpHead' -> None
  - [primary] sigPath:AmpHead.ampId (raw sigPath[1].ampId): 'BA4AFE4F-8832-40DE-8F17-FB760842E67E' -> None
  - [primary] sigPath:AmpHead.dspId (raw sigPath[1].dspId): 'BiasAmp2' -> 'FX2.TS9'
  - [primary] sigPath:AmpHead.link (raw sigPath[1].link): True -> None
  - [primary] sigPath:AmpHead.param[0] (raw sigPath[1].param[0].value): 0.6824554800987244 -> 0.6000000238418579
  - [primary] sigPath:AmpHead.param[1] (raw sigPath[1].param[1].value): 0.6588289737701416 -> 0.5
  - [primary] sigPath:AmpHead.param[2] (raw sigPath[1].param[2].value): 0.5108206272125244 -> 0.6000000238418579
  - [primary] sigPath:AmpHead.param[3] (raw sigPath[1].param[3].value): 0.5336672067642212 -> None
  - [primary] sigPath:AmpHead.param[4] (raw sigPath[1].param[4].value): 0.6156585812568665 -> None
  - [primary] sigPath:AmpHead.param[5] (raw sigPath[1].param[5].value): 0.5718919038772583 -> None
  - [primary] sigPath:AmpHead.selected (raw sigPath[1].selected): True -> False
  - [primary] sigPath:AmpCab.AmpType (raw sigPath[2].AmpType): 'AmpCab' -> 'AmpHead'
  - [primary] sigPath:AmpCab.link (raw sigPath[2].link): None -> True
  - [primary] sigPath:AmpCab.param[0] (raw sigPath[2].param[0].value): 0.014000000432133675 -> 0.6824554800987244
  - [primary] sigPath:AmpCab.param[10] (raw sigPath[2].param[10].value): 0 -> None
  - [primary] sigPath:AmpCab.param[11] (raw sigPath[2].param[11].value): 0.75 -> None
  - [primary] sigPath:AmpCab.param[12] (raw sigPath[2].param[12].value): 0 -> None
  - [primary] sigPath:AmpCab.param[13] (raw sigPath[2].param[13].value): 0.800000011920929 -> None
  - [primary] sigPath:AmpCab.param[14] (raw sigPath[2].param[14].value): 0.5 -> None
  - [primary] sigPath:AmpCab.param[15] (raw sigPath[2].param[15].value): 0.10000000149011612 -> None
  - [primary] sigPath:AmpCab.param[1] (raw sigPath[2].param[1].value): 1 -> 0.6588289737701416
  - [primary] sigPath:AmpCab.param[2] (raw sigPath[2].param[2].value): 0.7577639818191528 -> 0.5108206272125244
  - [primary] sigPath:AmpCab.param[3] (raw sigPath[2].param[3].value): 0 -> 0.5336672067642212
  - [primary] sigPath:AmpCab.param[4] (raw sigPath[2].param[4].value): 0.0010000000474974513 -> 0.6156585812568665
  - [primary] sigPath:AmpCab.param[5] (raw sigPath[2].param[5].value): 0.75 -> 0.5718919038772583
  - [primary] sigPath:AmpCab.param[6] (raw sigPath[2].param[6].value): 0 -> None
  - [primary] sigPath:AmpCab.param[7] (raw sigPath[2].param[7].value): 0.5078803300857544 -> None
  - [primary] sigPath:AmpCab.param[8] (raw sigPath[2].param[8].value): 0.5 -> None
  - [primary] sigPath:AmpCab.param[9] (raw sigPath[2].param[9].value): 0.1307467222213745 -> None
  - [primary] sigPath:?.AmpType (raw sigPath[3].AmpType): None -> 'AmpCab'
  - [primary] sigPath:?.ModulePresetName (raw sigPath[3].ModulePresetName): None -> ''
  - [primary] sigPath:?.active (raw sigPath[3].active): None -> True
  - [primary] sigPath:?.ampId (raw sigPath[3].ampId): None -> 'BA4AFE4F-8832-40DE-8F17-FB760842E67E'
  - [primary] sigPath:?.dspId (raw sigPath[3].dspId): None -> 'BiasAmp2'
  - [primary] sigPath:?.param[0] (raw sigPath[3].param[0].value): None -> 0.014000000432133675
  - [primary] sigPath:?.param[10] (raw sigPath[3].param[10].value): None -> 0
  - [primary] sigPath:?.param[11] (raw sigPath[3].param[11].value): None -> 0.75
  - [primary] sigPath:?.param[12] (raw sigPath[3].param[12].value): None -> 0
  - [primary] sigPath:?.param[13] (raw sigPath[3].param[13].value): None -> 0.800000011920929
  - [primary] sigPath:?.param[14] (raw sigPath[3].param[14].value): None -> 0.5
  - [primary] sigPath:?.param[15] (raw sigPath[3].param[15].value): None -> 0.10000000149011612
  - [primary] sigPath:?.param[1] (raw sigPath[3].param[1].value): None -> 1
  - [primary] sigPath:?.param[2] (raw sigPath[3].param[2].value): None -> 0.7577639818191528
  - [primary] sigPath:?.param[3] (raw sigPath[3].param[3].value): None -> 0
  - [primary] sigPath:?.param[4] (raw sigPath[3].param[4].value): None -> 0.0010000000474974513
  - [primary] sigPath:?.param[5] (raw sigPath[3].param[5].value): None -> 0.75
  - [primary] sigPath:?.param[6] (raw sigPath[3].param[6].value): None -> 0
  - [primary] sigPath:?.param[7] (raw sigPath[3].param[7].value): None -> 0.5078803300857544
  - [primary] sigPath:?.param[8] (raw sigPath[3].param[8].value): None -> 0.5
  - [primary] sigPath:?.param[9] (raw sigPath[3].param[9].value): None -> 0.1307467222213745
  - [primary] sigPath:?.selected (raw sigPath[3].selected): None -> False
  - inserted module FX2.TS9 params={0: 0.6000000238418579, 1: 0.5, 2: 0.6000000238418579} extra_keys=[]

