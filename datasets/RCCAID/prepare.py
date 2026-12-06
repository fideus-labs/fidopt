"""RCC-AID: one folder a patient, the kidneys, renal masses and cysts on a CT of TCGA's kidney cancer collections, from
the Imaging Data Commons (the annotations converted to DICOM by IDC, doi.org/10.5281/zenodo.22284133, CC BY 4.0) and
TCIA (the CTs of TCGA-KIRC, TCGA-KIRP and TCGA-KICH, CC BY 3.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The annotations are 129 DICOM label map segmentations (IDC release 25), one a CT series: 0 background, 1 kidney, 2 mass,
3 cyst (91 of them hold no cyst). SEGMENTATIONS lists them as IDC's index gives them (idc-index 0.13.0, idc-index-data
25.0.0): patient, collection, study date, the phase IDC's series description names, the file in IDC's public bucket
(its series' crdc UUID, a new one at any revision) and its MD5, the bucket's ETag.

A case is a patient: the earliest study, then the venous, arterial and delayed phase in that order, then the file's
name. The pool is every patient but those the corpus may hold elsewhere (LEFT_OUT); --pool prints each with its
collection.

For each case, the segmentation is read from IDC's bucket and its CT series from TCIA's NBIA API, both without an
account, into RAW:

- image.nii.gz: the series the segmentation names, as CPTACPDALesions/prepare.py reads a series (its slices' own
  positions, axial, Hounsfield units in 16 bits), cut to the slices the segmentation covers (TCGA-BP-4965's series has
  three slices below them);
- labels.nii.gz, on that grid: each frame of the segmentation put on the slice of the CT image its frame names, after
  checking that it lies there; 1 kidneys, 2 kidney_tumour, 3 kidney_cyst.

Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import idc_file

spec = importlib.util.spec_from_file_location("cptac_prepare", Path(__file__).resolve().parents[1] / "CPTACPDALesions" / "prepare.py")
cptac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cptac)

PHASES = ["venous", "arterial", "delayed"]
SEGMENTS = {1: "Kidney", 2: "Mass", 3: "Cyst"}
L2R = "L2R_AbdomenMRCT holds this patient's CT and MR (Learn2Reg AbdomenMRCT)"
MR = "has MR in IDC, and TotalSegMR and LiverSegmentsMR hold MR of IDC whose patients are not all known"
LEFT_OUT = {p: L2R for p in ["TCGA-B8-5158", "TCGA-B8-5551", "TCGA-G7-7502", "TCGA-G7-A8LC"]} | {p: MR for p in [
    "TCGA-B8-5550", "TCGA-B9-7268", "TCGA-BP-4807", "TCGA-BP-4989", "TCGA-CW-5585", "TCGA-CW-5588", "TCGA-G7-6797",
    "TCGA-G7-A4TM", "TCGA-G7-A8LD"]}
SEGMENTATIONS = """
TCGA-B0-5097 KIRC 1992-11-18 arterial 9ae9e7ad-0b5a-4442-824b-f55db1092cd8/65b29370-c2eb-4ba5-90a4-3a427f3c0abb.dcm b3e9bc8e297860fb6429b54016c461d1
TCGA-B0-5115 KIRC 1992-06-17 delayed 0493ad08-5351-4d1e-af61-f4941a60e0b6/deb8ecfd-7670-4b9a-bfe9-740ecb915281.dcm dff88c203225a55d728f6fe63c222ef2
TCGA-B8-4148 KIRC 2003-04-02 arterial 2e418095-deac-4d8c-9bba-f94ef6967fe4/0eed5831-8aaa-4165-819c-75519f38cb82.dcm 3e72cfbad36ce44ad16739fac0995ae7
TCGA-B8-4154 KIRC 2003-08-13 venous 3acccc7f-9c9b-41f7-b34a-159292649201/3062a7e0-49f8-4dd6-b195-091fdaa73f32.dcm 03ac6ae543ecd98b709ba4d9f580ff39
TCGA-B8-4619 KIRC 2003-10-15 delayed 34dc9611-144b-4fc0-b39c-c4e112fa95f6/c2866928-8ac3-4d5c-8cb3-e7511fe0cd33.dcm e9226a16983b1f99a32f16935b5d1565
TCGA-B8-4620 KIRC 2002-05-09 arterial 1967a5b4-2bb0-47fa-9744-597e5ac03b93/c48278dd-f951-493f-abb0-61f444f391b6.dcm 9b5e9726f48857a6c3459ee41d2cb856
TCGA-B8-5158 KIRC 2003-12-28 arterial d916d1da-302e-4e74-86bb-87744ae42899/c12e1102-c34c-4e20-ad06-68737013253b.dcm 4d7c107d43c74d69eb25e042084ef15c
TCGA-B8-5158 KIRC 2003-12-28 delayed 224e6f14-fe1f-4c01-b2fb-4315fd2d73b5/1eec24bf-8e52-434e-aa2d-9763d60e6084.dcm 38652608c1cc10ddc6be237819bc09f6
TCGA-B8-5164 KIRC 2003-10-23 arterial 4b96d860-a252-49be-be82-d4f1b87fa22a/ded7632d-82c7-4f10-bfc5-13991148b139.dcm f73e32d6396fd97f656ad86d3e296452
TCGA-B8-5165 KIRC 2003-09-25 arterial b0621ef8-192d-4b00-8965-b09e3f82525b/a224cff4-ca0d-47a3-ac14-99ea2eb67c97.dcm 3ecdfb64eb4b9a906b7fdabe2eea713b
TCGA-B8-5549 KIRC 2004-03-17 arterial 5d9ddda7-fc77-480f-92b1-f05e72c6c741/1005797d-2f5b-4af4-8911-03b45cfe9c0d.dcm fe6924270d442278f7cb273f02e25c93
TCGA-B8-5549 KIRC 2004-03-17 delayed e3f3ecb1-c1a7-4e21-9c35-54ac53ff4d48/e437dbf7-92f2-4899-b490-5187785bde88.dcm 522d8bc79f96811de43b26d292da39d3
TCGA-B8-5550 KIRC 2004-03-10 arterial bbb87d4b-8d33-4c37-ae1c-e58dcfb603aa/2edac182-3222-4195-92d5-75bfca2f0726.dcm 1a056952d3b891961714374abfedce24
TCGA-B8-5551 KIRC 2004-02-18 arterial b628228e-4d40-4d9d-a30a-cf9f4ba23857/049229e6-bc48-4890-bb2b-284beef710ef.dcm 9ad554e2a77b03f1ceccb4388001fe89
TCGA-B8-A54G KIRC 2005-08-19 delayed fc9354b7-c391-4b82-bc6f-f7b9f070ac52/b541a5b2-71e3-4635-8fb7-a6bc2356a9cb.dcm 932c1ae22c586f6e5bccfcf620482151
TCGA-B9-4114 KIRP 2002-05-01 delayed 6b6562b7-971b-4a7b-a2eb-a466b4a08adc/92f507e3-f87f-4d09-acf8-a62f4ebdd5a9.dcm ce7927d4464fe1d0460372991551c2e7
TCGA-B9-4114 KIRP 2002-10-02 venous 54afa411-9563-491f-9355-91ace1e57e2e/52492adf-c516-4703-a2e2-52369bdcd5f1.dcm f0bda9de6e2cbc9a596d9c12308aed54
TCGA-B9-4117 KIRP 2002-08-25 arterial af2e00b5-c7c0-4415-84b2-a41e7fc3c107/550ffd68-019d-4cf6-af90-1d6993956240.dcm 1e37d7f400d42a3da76bcb5685b686de
TCGA-B9-4117 KIRP 2002-08-25 delayed 03f59cc0-99dc-4312-b97a-86fe7e0a0322/6d4cc19d-e00e-490f-821d-e89e287ddacd.dcm 7a60eb99232fe80bc75cd78009faf346
TCGA-B9-4617 KIRP 2002-12-18 arterial 571e9f97-971b-410b-bd4e-c8b29853bf64/813d7788-b0e3-4bc1-9dfe-32bfa890a7d7.dcm 4e852d92d3de7c4ea028eefd1118efde
TCGA-B9-4617 KIRP 2002-12-18 delayed df9c5b3c-a75d-4481-b11a-c978019c534b/648c681f-9b81-4b0a-ab25-d1076557c78c.dcm 37e508b2a7728edaae490b414a29086b
TCGA-B9-5156 KIRP 2002-06-27 venous f4d14f7f-bece-4dd3-9fa3-72f9dc48c597/8693caf9-2f75-4b25-b8fc-9d0accf87ba1.dcm 5c7e87004b726515f6fcf6765e3a39d6
TCGA-B9-7268 KIRP 2004-11-16 arterial 19ca78b5-3473-4b63-a2c9-7a2ef8811456/9c90fdc3-eadd-484c-a396-f06e72386ffd.dcm 29d46e9b612d1f38c5340a107b133900
TCGA-B9-7268 KIRP 2004-11-16 delayed e0ed5af6-853d-4895-b367-de31f7be3f90/53401ff3-3550-4156-a378-84fa0b66dfa1.dcm 36b5a298d2e58350cac54566e1dd2c4c
TCGA-BP-4345 KIRC 1989-11-21 venous 084b1d8c-4162-41c5-ae53-f61a5efb41a1/f62bc43c-29f4-4404-a530-478307b8cd5b.dcm 6d1e815e7c1278c8744b9a328d3fc167
TCGA-BP-4347 KIRC 1989-11-01 delayed 66fd7f92-1d6f-4e68-be0f-42a3e99a7903/cf07eb7e-9a5d-4f7b-9ce8-559606966d93.dcm 3aa4d498ae2f862d264edd51f2c14ddc
TCGA-BP-4352 KIRC 1991-05-08 venous d661bf0b-673a-41ce-b03a-fe011b5a1f20/362b3d49-a0b4-4318-a98f-bf01fba6201d.dcm 5cae255b3e6a602353745ec6d18e01f8
TCGA-BP-4353 KIRC 1991-06-12 delayed da7aefd3-e167-43ea-a602-881c8e5fe258/d8b60dba-7720-4b04-9d47-285a851f9dd1.dcm ee23ed19e01b817ccd4ca2190d83ff08
TCGA-BP-4768 KIRC 1988-06-20 delayed eac307cf-d3fa-43dd-a553-bc1aa289a754/d050d2af-1902-472e-938a-97544b8c7f08.dcm 4355460ee280520fd1015f9a080a4062
TCGA-BP-4770 KIRC 1988-08-16 venous 523f158a-8862-4fb5-8118-0be681a73af8/e453473a-aa14-4849-b050-eff057f92203.dcm 61a7aeba2b79df2f8a6bec89d1cd766e
TCGA-BP-4777 KIRC 1988-10-26 delayed 52d92c5a-1838-4991-8498-c936a6e5f4ee/bfe1cf4e-3187-497a-815d-e4880cd22555.dcm 1d7a19bbce6faa0b889e0d820d8f5886
TCGA-BP-4784 KIRC 1989-03-18 delayed e3e8db4e-392e-4ff9-9313-1b1a9a881406/d6a93c92-581e-4117-a69d-8a3e76ead980.dcm 24e7b37516b3d0e767c3a71ebee7e0c8
TCGA-BP-4789 KIRC 1990-10-22 venous ba237a4f-33ce-42a2-a1eb-7f9ca6455a9d/80368870-307d-42ed-b09a-dcf7c629315f.dcm e304ad13e67836a232b89978aec6e5ab
TCGA-BP-4790 KIRC 1990-10-21 venous c7351fcf-d69c-47cf-86b7-df4ed8268f35/c31de052-3089-4f2f-be9f-db6db76d80a0.dcm 3533c97f7e7f0c6ac51dd0b6739ac68a
TCGA-BP-4797 KIRC 1991-02-26 venous acb44e6e-de46-43c8-a704-b2ec064259eb/90e19b42-8ba1-4c25-813b-2beb224d8183.dcm 7789a0d822341621bf60262d3e9241b3
TCGA-BP-4807 KIRC 1991-08-28 delayed c798260c-0a06-4847-98dc-5b8981c05724/d8cc7efd-7940-41dd-b9da-e8173201d2c6.dcm fcbd3776c2e70296abd8e404949d7c69
TCGA-BP-4962 KIRC 1989-04-08 venous 5a467a84-9432-4668-add4-7d50731a5fea/11ea89c5-40ed-4a43-8c9e-28898d22fa1b.dcm a3311a56390ad6f96dca64e848add4fd
TCGA-BP-4965 KIRC 1989-02-14 delayed d08fe9d5-501e-46d8-b7c4-759f9f43d941/d613b9a0-b777-4923-83bc-8beb1a3c34d5.dcm 57e3b517bd6914fbd64a741e7bea097c
TCGA-BP-4970 KIRC 1989-09-05 delayed 99268a49-7637-4fea-b338-8ebd5d8806ca/6c5f61e5-5021-4a4d-922a-59dd4a83970a.dcm 6216dbf426c61500af455745e0f91341
TCGA-BP-4971 KIRC 1989-09-27 delayed cf3fe4a7-6086-4563-acfd-d9ce1871ddfb/c9438fe1-facb-4814-b2b6-9c67f0a8207c.dcm 0e3072dd5e1a835a48c2f15d6b1ae7ec
TCGA-BP-4971 KIRC 1989-09-27 venous 6264009d-61bf-4fcf-b889-178e8b23d5ad/da305fbb-9648-49f4-bcd2-74678084cd0f.dcm 7832c443b7711fd229664bc00ed37d22
TCGA-BP-4975 KIRC 1990-01-05 delayed afaafd20-9522-4d0f-a58a-19a296f01108/b8baaf2b-a033-44d7-9b2a-94aa80d69a5d.dcm 20d5a39b6c165426a934a86808789b61
TCGA-BP-4977 KIRC 1990-01-23 venous b54ef78f-6a9c-4836-b180-217d4ae38dcf/88c51e2c-6cb7-4f7c-b118-3d9a02b93fdf.dcm dfb24542f49786535093d8bf74fc0325
TCGA-BP-4986 KIRC 1990-06-24 venous a8f6c931-fbe0-45ae-bac7-1564dd90c4c4/487b0c4c-f92a-4994-aaec-af139b188d74.dcm 259b2c4a2a67bb8c4c141624aa96dd4d
TCGA-BP-4989 KIRC 1990-05-16 venous 754c47c9-c609-41a1-ac84-022cd783daa4/fc666572-b16a-4646-9461-1bdc1e0243f3.dcm 0df56d7db3138f2b4c9ce2942811f0ab
TCGA-BP-4995 KIRC 1990-10-08 venous aae5aed4-0687-4bd5-8407-5cc3925ae24e/ee8e74ec-68ae-46b8-98d6-148c07b945ef.dcm 1183cac07b62dd41847e175f4de6d0cf
TCGA-BP-5001 KIRC 1990-09-19 venous 28fa9139-b5fd-4667-aa5b-a094f613bbfc/6c96bcd2-4341-4b9f-8d7f-604e3aeae6a1.dcm 8d93f2ee4d45c65656332304b55bc791
TCGA-BP-5004 KIRC 1991-02-05 delayed 45735f1a-adc2-49f1-832c-e75dd03f7807/d271c01f-eb58-4fdd-bb09-5c142636f7c3.dcm 5492ccbbeff8465c0b631f0b939335e6
TCGA-BP-5009 KIRC 1991-06-29 venous db3ec59d-eb1a-409b-87db-6d01eb4d135e/8bcd65f3-72bf-4717-a59c-323a82f2b644.dcm 3892924eeb2d86939e2edb24312560ee
TCGA-BP-5184 KIRC 1991-04-21 delayed bfb1a3bc-d67b-4607-aa42-74d7bcc2184b/b8541d76-9f1a-4ef1-a0b7-acb5ffc651db.dcm d509e89a45f291744ff21db6300bfcf7
TCGA-BP-5186 KIRC 1991-04-23 venous ba3899a3-2b3b-463e-8051-68a56b6bf722/7bfb5614-dd72-4eac-bc09-ff3252d995ea.dcm 281891d71f343079d9d2f278bffa24c1
TCGA-BP-5196 KIRC 1991-10-28 delayed 3b36f945-3dd0-4159-93e6-44f74a8f6622/4f1e643d-f7b0-43ce-b267-37511e0a4f61.dcm dade52705dbce8823ef8ad6e8de1726a
TCGA-BP-5196 KIRC 1991-10-28 venous d590f0bb-e785-47ab-ba8d-d07c2e05a7f6/95a3ae8f-0202-4ce5-b274-0916b01b604c.dcm 0e05b1290a90dc7bbfeac428eff13bc9
TCGA-CJ-4635 KIRC 1994-06-02 delayed 2b09128d-444a-4476-80c0-a7f27763f3ff/eb8bb818-126d-422e-b2c7-aae0e5f00957.dcm c5bb3f09abfb67ab15970790dc1035ce
TCGA-CJ-4870 KIRC 1993-12-02 delayed 71548e91-8283-46fc-af75-a593aab237df/f2abd9b5-9909-42f3-a55a-f41dca7836ad.dcm 33a5cbf695312fd870722d6b148b2409
TCGA-CJ-4893 KIRC 1995-01-18 delayed 1f9dbe09-9e09-452d-b7fd-52412b6c5baf/6b79d76c-ca04-4ba1-b593-a2ddee64b80f.dcm 5eb3b45a97de5d4ea19e869bc2f0d314
TCGA-CJ-4894 KIRC 1995-02-04 delayed f3624980-4027-4a60-b08d-a2878e505f14/074467b9-0c61-4382-bad9-7464055ea92a.dcm 2c1cde413b3ff140e67b2ec7c27503c3
TCGA-CJ-4897 KIRC 1995-08-20 delayed 118a16dc-51fc-4895-a087-26e434bbc320/60f5cdcd-d019-4c61-aa6c-f16e2d8a30e2.dcm d5ca921a91def278972dd199cbed9551
TCGA-CJ-4902 KIRC 1995-12-09 venous 3726bf6d-422d-4288-970e-867cacc217ae/ed973590-34d0-4577-aa53-e27cc0fba9de.dcm b3e2424be109d178011f024fcbc790a8
TCGA-CJ-4918 KIRC 1994-10-20 delayed 3f714026-3b48-46ca-89a5-90b452fb8d90/a8164fce-ed7b-4ee1-b1e4-c3ff2a1e1d4e.dcm bbaf9f62d5976503b7474cf3e340125a
TCGA-CJ-5679 KIRC 1993-09-05 delayed c508112a-f4d3-449e-9b91-6815cf40d99a/3599e5d7-c9ff-4222-9ace-5482f8450416.dcm c519ea69da6c89fa01063dd5d6cdd500
TCGA-CJ-5686 KIRC 1995-05-06 arterial fd890d0b-b877-428b-8b5f-093bb6b107db/0454e660-c7c3-46c2-853f-b0ad766df33d.dcm 91cd2763565054629de1a80637cf85b3
TCGA-CW-5585 KIRC 1991-06-03 venous 2a973728-e2f5-4046-af09-c0cf797f452e/5fcb04c0-8c14-4fdc-9f8e-f57ebe1eb6c4.dcm c07f955c1e41b6248cd4018c615e595c
TCGA-CW-5585 KIRC 1991-09-03 delayed 0f2abae8-df1e-4048-8e28-2c6b3fb4a800/2966d208-ef58-4a7c-a62b-5bee89b63788.dcm e3a8344063306c3c2dac2c18af0f08e6
TCGA-CW-5585 KIRC 1992-03-24 venous 40784253-0730-4657-9480-557d239507d0/e93e226b-82a7-4f01-8ece-c77fe83d7d00.dcm c6ac6d132ce5f483729a1ce5880f8c25
TCGA-CW-5585 KIRC 1992-06-30 venous 953396c5-ba8d-4ad0-95a0-dc8ada58fc82/e4916326-c1cc-453d-b2c1-a2e622e875cc.dcm 0a6bb5f989fb6a91143b772b1eab2d4a
TCGA-CW-5585 KIRC 1992-09-01 venous 9aeca2ac-8409-402b-a005-85243178af52/75932e34-9082-4bb0-9a90-508846423be5.dcm d739435bb9ee3ecff6a62e1185135cd9
TCGA-CW-5585 KIRC 1995-03-19 venous 10749bce-2f1c-427c-9da7-0b5d2e003754/15746814-7019-49d4-877c-aecb272a03d6.dcm 23f8803d80d341d0e5e5700cd03145b2
TCGA-CW-5585 KIRC 1998-09-25 venous dd3f4631-566f-4592-a9cf-ec85dc97e700/5b35ddf3-e353-4e92-9caf-da30b583ea31.dcm ee7825e2210887c60adcbef1bd031b3a
TCGA-CW-5588 KIRC 1991-11-30 venous 443a89e4-3a1f-4267-a042-fa0960781888/a9fa7771-74ec-4d6b-954c-72b49f1a0c36.dcm a13e91cf0a5eba558268b30873bab80b
TCGA-CW-5589 KIRC 1992-10-30 delayed 9176260d-fef4-4c79-98b4-fb8632cf0c3a/63b9b328-1b6d-4e53-b316-bd4fcf3c0027.dcm 8c5ed8290a45abf5686aec99eb979df1
TCGA-CW-5589 KIRC 1998-06-05 arterial 3161fa2c-bf1e-4e1a-9b1f-426c28cb56c1/e74ac74b-c40a-48c1-91a5-0f1a6ba0f49b.dcm cd13cb2592d56e5039f3ee289cecb36d
TCGA-CW-5589 KIRC 1999-05-07 venous 7ab52718-2ccc-44cb-b334-42e9d149232b/8d7bdf7d-01bd-419a-80ff-4773fc69af84.dcm 28284c723127525392aacb159c8e6748
TCGA-CW-5589 KIRC 2000-04-17 arterial cbfa2ae0-c3a3-4e58-bec7-d441ba1dfa90/8784d830-34c4-4e7d-af04-51d49f82fd8b.dcm 3175bcd54374ecd2b536262839562d7f
TCGA-CW-5590 KIRC 1991-06-04 delayed 75646f81-5de9-4a55-9a4a-00781c7737ea/d100231a-9349-4c39-8ac9-1d8a2e2e9c85.dcm 3103a7d8f933b4b1d3caaf92880ab2bf
TCGA-CW-5590 KIRC 1993-04-02 delayed 75246515-6048-4249-a138-90db78ec0758/7e116068-8012-424a-a0bd-c9578c12932f.dcm f82cbef9f25b6372c7d78e1757258d08
TCGA-CW-6088 KIRC 1992-01-04 venous eba8fcc5-c11f-4ee0-927a-f0f905c7fbb3/c9446e5d-046c-42e4-9037-2db55b4a3ae6.dcm 5cb20b090cec32341201b2332dc9e8f6
TCGA-CW-6088 KIRC 1994-02-28 venous 716b5596-388e-470c-8bd1-43e52f4e6aba/23352159-5250-433f-9a2d-5b5eb6274245.dcm 84335881d2bf3933fde3a3f52a19d8d8
TCGA-CW-6088 KIRC 1995-02-26 delayed 8d22c03c-b320-4054-b544-acfb91911691/d86382e7-a970-417a-be02-81e806b95f10.dcm 8a0d77a470f2fc5b0e9acffba83f96f3
TCGA-CW-6088 KIRC 1996-03-24 venous c2b43814-377f-4cac-acd5-b4ea1bebf1a5/9491c2aa-5fea-4262-b7a6-6d85f5e960fe.dcm a4efb746da16a46fb3dad06be9b72dd9
TCGA-CW-6088 KIRC 1997-04-12 venous 01e8d0c4-ff21-42ab-9a40-9037af11ce47/6cfd7a78-1bb6-4b0a-b31a-ed278500a3b1.dcm f1bf2e00928b4259d5c46b962ea62adb
TCGA-CZ-4858 KIRC 1996-11-08 delayed 37569bde-d26a-408d-aed1-ba86849a3627/8d2a8b8b-0e09-4857-856f-924483f07d4b.dcm 0d02ba7528b5ecac12fe97f031e38b53
TCGA-CZ-4859 KIRC 1996-11-05 delayed 395eca16-bb92-4bb0-a531-7d271253fec0/23e89d50-058c-4275-b261-ca83508a219e.dcm 1b457659bcdf07c08aeb188534d1e050
TCGA-CZ-4866 KIRC 1997-04-16 venous 358c2868-a23d-447c-815b-a8bd695338b9/79f5e360-cf54-4de8-bbe3-a0badd560fd4.dcm b88aa685b82340eec74deed1ebd8ea8a
TCGA-CZ-5451 KIRC 1997-06-05 venous d3f6d024-cbe9-44d1-ace8-5f307fe46fdf/5ca36c5b-8e09-44be-8dc0-f79d014f9078.dcm e180be3e0728f77fd56a02eae8a9ae4a
TCGA-CZ-5452 KIRC 1997-06-07 delayed a31e13ec-e114-4a4b-8649-0642b8e61149/24fa0fb4-5ab6-426d-8e19-ff207ba025f0.dcm f269ba87c0a2b98a5f27042b4e9b7f29
TCGA-CZ-5984 KIRC 1996-10-13 delayed 41c69b4d-aded-4b21-a210-29a7ffbb26fd/98fe2965-cacc-4b7b-9bbc-40cf682614ea.dcm 6a13759316d67c47cec9c230d391334e
TCGA-DV-5565 KIRC 1996-11-01 venous bbf63b29-bcbc-4491-87a1-402e13ce04e3/1bfaa177-f058-400d-8bb3-d06f64516fbe.dcm 52f7734b190006484910dc737b8b15cc
TCGA-DV-5567 KIRC 1997-06-06 delayed a6b453e6-664a-413e-89f3-2fdd6585291a/6d55f151-8d63-442a-bf1a-61ee8ed06d12.dcm a18b9c9cf410ace866813b9ed9d1bd64
TCGA-DV-5568 KIRC 1999-02-11 arterial 91c64b21-fe8a-4a6b-a5ed-a84cc13086ff/f5cf9f19-899d-4119-8205-4055524c7040.dcm cca7630a0902e10233276104c50f95f3
TCGA-DV-5568 KIRC 1999-02-11 venous f23045a5-8aab-4302-99a4-eba0855f3123/c18ff889-83cd-4941-a3cf-933982361a2c.dcm 3f2cdf961ef56089f84bb1474ae2d1d9
TCGA-DV-5568 KIRC 1999-02-11 venous 11a3afcf-bd5d-4331-89da-27b4b5ef0082/11186379-6b41-4310-9740-175a4712dc9b.dcm 62dc2dfc8d1ca25885f6a0ce5f837864
TCGA-DV-5574 KIRC 1998-02-05 arterial 261406ba-4664-4af8-acaa-340eaf238b4a/66efcfba-0e6c-4194-9d67-f6cea7619629.dcm d06d14427e4aaa761ac2098a0a7210cf
TCGA-DV-A4W0 KIRC 1998-03-23 arterial 4bdfb83c-02b7-40d6-8186-0db0866aabf0/0be36fb0-3865-44f8-920f-e8303d51be79.dcm aa2e6e5cf798d6f22f8c6b6a33b09c96
TCGA-DW-5560 KIRP 2001-04-28 arterial 9b69bb10-9dba-4528-9aae-6fbfb8a80477/c89944e6-f409-4e47-a1cd-416d8aafd02a.dcm 4e64dacf30f4f14f300ae7c1a4e14f7a
TCGA-DW-7840 KIRP 2003-04-18 venous 853d1daa-176d-4af2-82fd-e4608fb80b6e/b78ff27f-1a33-4c6f-a6ee-204857f8498f.dcm 46a732e44aa0b6659e9cd2ffff7133ba
TCGA-G7-6792 KIRP 2001-03-20 venous 6e7edca6-740a-474a-a568-b7a830cae2bf/f1a14811-731c-4eac-b51d-455c4faacf92.dcm 90aa5465afff134d5a185660d4b39f30
TCGA-G7-6796 KIRP 2002-08-08 delayed 77472553-07f1-437f-bf21-9079be871c59/cf00756d-f373-42a2-bde4-d9fed621ac76.dcm 95ca1efcdfb8373a21d67339065c1c98
TCGA-G7-6796 KIRP 2002-08-08 delayed 0f4cc44c-c22e-42b6-898b-92d103d3e8ba/9ee577e9-dddf-4256-9c70-aa542309276d.dcm a7d5ef72127c57c1ca85c97edadce377
TCGA-G7-6797 KIRP 2003-08-26 delayed c2c77736-5ae2-4415-967f-5d52003139e9/2bac2cfd-0ce2-46bb-ac2c-83f03293122b.dcm 48364376126d25e39e1f8059fe538834
TCGA-G7-6797 KIRP 2003-08-26 delayed 6dee5d93-3d42-47f0-8fe6-ebf0f1bbe5db/6034ec37-e798-49e4-8f4b-0799b194708d.dcm d11ef4205ec9358d104acc708ebe8b63
TCGA-G7-6797 KIRP 2003-08-26 delayed 5395b1d7-cec3-4d02-9f87-aafa6b6b5e1b/36741bc9-8574-4cfe-9c10-b8594041f16e.dcm 9877249899efa7fc9e24cffd2df85def
TCGA-G7-7501 KIRP 2005-01-16 venous a806e5d6-466a-4593-916a-cc4a20eaebda/32003499-0070-477f-9f98-7bf5f8f2ba46.dcm 598e31feefdffb7d031511ee1536f1a8
TCGA-G7-7502 KIRP 2005-01-11 venous e3b30b97-d722-4ce3-904a-ce6e6799a6c6/650877d7-bc31-46e2-9aee-e7e0b2e2700d.dcm f3feb283335a976be4a3c3b2a73f9bdc
TCGA-G7-A4TM KIRP 2005-08-24 delayed 8567c416-27da-4cda-b0eb-2595ebc278d7/ff021e07-3958-4e87-aecf-a0faf3893bad.dcm 3768700c042ea293faba464122ba542b
TCGA-G7-A4TM KIRP 2005-08-24 venous aa31e1ec-9252-46f8-8faa-76ba565fc474/3011b095-322f-427d-8700-253306845fb8.dcm 33bc9a176fad1daf46f21ab7bbd8c11e
TCGA-G7-A8LB KIRP 2007-03-26 delayed a1aef6e5-9aba-4da6-9aef-2c189a9a610c/0fe42cb3-7fff-4700-a423-a2159114771e.dcm 8bb34c27cf8ddf41d5fedf65b16dcc60
TCGA-G7-A8LB KIRP 2007-03-26 venous 3c915779-026e-49db-bfcf-9830bf3efcb1/6245216b-be7d-4cef-bd82-fc396be5531c.dcm 09414bc230fa2f43663d3595e476e7bc
TCGA-G7-A8LC KIRP 2007-02-16 arterial 7967931d-0849-48c8-9092-7345b5e40921/de53d62d-9d59-40b6-8982-cb8f4148b228.dcm 0dde68c7860ac277964beecc91f9829f
TCGA-G7-A8LC KIRP 2007-02-16 delayed d7ca6b41-7588-4826-9726-7cc9c37ecb2f/e1f79c13-b52d-4eb2-85ae-21b6a38bf973.dcm a4e63e45b429f8d7d1cf9392e048c005
TCGA-G7-A8LD KIRP 2006-07-20 venous 1e9c3ed6-155b-4175-8ff2-899d94ecf7f3/acd485ba-ad65-4551-872a-1aa74b00e4b7.dcm 3d3218ce2e781b30c50e00b29806d233
TCGA-KM-8440 KICH 2001-05-15 arterial ac36af44-d974-4a71-8454-c63638dd3fa9/66bcc910-210e-47b6-b8ae-6f5928bbc810.dcm 9a9f2d38bc3a94c641475aaef0995eeb
TCGA-KM-8440 KICH 2001-05-15 arterial c9dc8a95-562b-4ca3-b48c-dff488b5aad2/223d2fd4-6b1e-471e-9a0b-0bac5236415e.dcm 30aa700496e75af638e1475af2fb56c2
TCGA-KM-8440 KICH 2001-05-15 venous ac73c457-798c-45d5-a670-9aef0868fd17/b5706ea4-8203-4179-aeba-2f83720a8663.dcm 0e4b0c3ec6178ef19d79df8b606f5b6b
TCGA-KM-8440 KICH 2001-05-15 venous f62c8bf1-c62d-4e92-b6f5-6a42821ee8ed/70932991-ba72-4bce-9973-9a910345ef4f.dcm 0c0f53516e76637a6abed68d8a992344
TCGA-KM-8441 KICH 2003-05-06 arterial 2fc41239-48c8-4323-b60e-0d42f809bb93/5cf6a060-84af-4c7d-ae30-55d0db50f8c2.dcm 2f5b65c18c7528314b69535fc9330a95
TCGA-KM-8442 KICH 2001-08-31 arterial 13c4361b-b4a6-4654-ad8d-ad635c8ce6b7/9f99f3a7-ed43-4fa4-aff6-b2807e7a737d.dcm 09d8c910d00eb0653de4845c0f5aaa54
TCGA-KM-8442 KICH 2001-08-31 arterial 7b2eeefc-edf0-4e4d-9c24-fbc676f20beb/7f2e179a-81ce-46a0-a954-6a6bd94e300a.dcm 2572bde306b6f9fa8301f67b96c095a5
TCGA-KM-8442 KICH 2001-08-31 venous 30033d36-bb3b-4db2-a2c1-a532708f4e5f/45e26bc8-375a-4345-9f23-925f526fbbe2.dcm 3b49c68f4fdc932c7603b744bb0bf699
TCGA-KM-8442 KICH 2001-08-31 venous 997b2194-05ba-491f-a008-73c1a8157af9/578335ce-bae8-4aa0-8387-10e30b4e14e6.dcm 0404b2525f6f76114eeb95c0558b4820
TCGA-KM-8443 KICH 2000-12-12 delayed 9b6a3b0c-806b-4007-a18d-fb6941fcbb59/6a2b97b1-5bea-4b9f-877c-0abfbb5a0f4e.dcm 1e044dfff74a5cdfa10be4d2091d13cb
TCGA-KM-8639 KICH 1997-01-15 arterial 986d4dcb-b299-450e-8113-6ce211fc46de/63684b7b-03f8-437b-8529-664774ccf905.dcm 5f98759f9f6790ccd840a9248690548c
TCGA-KM-8639 KICH 1997-01-15 delayed eb77c07a-7631-411c-af60-d5d8a11c4546/c87f2683-693e-4363-a6fa-74bdbad6c210.dcm f83c9cf2023bd66ab8c8956c83230d1f
TCGA-KN-8419 KICH 1995-12-17 delayed 0f1b0edf-5302-4b54-a5c3-0fbdf7e29fa6/0ab8973f-693d-4c74-973d-18f19aed3bb1.dcm 230fc530bb4e8b39d618a3c166325f27
TCGA-KN-8422 KICH 1997-01-27 venous 8e1e4c5d-f0e7-4a09-a8cd-af5ba7f1c830/0ab601a0-e09f-4315-9751-fac5e716d336.dcm 3792b86f936507dc790dedffbeb6af4d
TCGA-KN-8424 KICH 1997-05-10 delayed 7b9e31d7-07e9-4637-858d-cb538d93f6c2/2fbecc4f-3d4b-4b49-95a9-c1f774d01510.dcm d146a4820635839948509378c1d0f534
TCGA-KN-8425 KICH 1997-07-13 delayed bebfacca-1fc2-478a-a6d4-61c23b5e9979/1da0a8a3-1bec-4953-97a7-5d1143b7134c.dcm c68bd2c9013b6a62940b0b8ead4251c6
TCGA-KN-8425 KICH 1997-07-13 venous 77a4fb8f-68c6-481d-bf86-bd4bb2fbfb9b/3bd4b6c4-be2c-4143-bdeb-e1993d9cf99e.dcm a5eee542e56f99c4a51e54bf877152ba
TCGA-KN-8430 KICH 1998-08-24 delayed a204e8cb-1a16-4b2b-ac0d-760f96413d39/0f168740-9798-4ca6-b1bd-fa0e668a6e36.dcm d9a642d239b5222601a108287e221ee8
"""


def cases() -> dict[str, list[str]]:
    """patient: the row of its segmentation, as the case rule chooses it."""
    rows = sorted((line.split() for line in SEGMENTATIONS.strip().splitlines()), key=lambda r: (r[0], r[2], PHASES.index(r[3]), r[4]))
    found = {}
    for row in rows:
        if row[0] not in LEFT_OUT:
            found.setdefault(row[0], row)
    return found


def labels(segmentation: pydicom.Dataset, image: sitk.Image, slices: dict[str, int]) -> sitk.Image:
    """The label map on the image's grid, each frame on the slice it names."""
    segments = {int(s.SegmentNumber): s.SegmentLabel for s in segmentation.SegmentSequence if s.SegmentNumber}
    assert segments in ({1: "Kidney", 2: "Mass"}, SEGMENTS), segments
    shared = segmentation.SharedFunctionalGroupsSequence[0]
    assert np.allclose([float(v) for v in shared.PlaneOrientationSequence[0].ImageOrientationPatient], [*image.GetDirection()[0:9:3], *image.GetDirection()[1:9:3]], atol=1e-3)
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing][::-1], image.GetSpacing()[:2], atol=1e-4)
    frames = segmentation.pixel_array.reshape(-1, segmentation.Rows, segmentation.Columns)
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    assert frames.shape[1:] == array.shape[1:], (frames.shape, array.shape)
    for frame, group in zip(frames, segmentation.PerFrameFunctionalGroupsSequence):
        k = slices[group.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID]
        position = [float(v) for v in group.PlanePositionSequence[0].ImagePositionPatient]
        assert np.allclose(image.TransformPhysicalPointToContinuousIndex(position), (0, 0, k), atol=0.05), (k, position)
        array[k] = frame
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out


def main(argv: list[str]) -> None:
    found = cases()
    if argv[0] == "--pool":
        for patient, row in sorted(found.items()):
            (Path(argv[1]) / patient).mkdir(parents=True, exist_ok=True)
            print(patient, row[1], sep="\t")
        return
    raw, out = Path(argv[0]), Path(argv[1])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    for patient in argv[2:] or info["cases"] + info["development"]:
        _, collection, date, phase, key, md5 = found[patient]
        segmentation = pydicom.dcmread(idc_file(raw, key, md5))
        assert segmentation.PatientID == patient and segmentation.SegmentationType == "LABELMAP", patient
        (series,) = segmentation.ReferencedSeriesSequence
        sources = {g.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID for g in segmentation.PerFrameFunctionalGroupsSequence}
        image, slices = cptac.read(raw, series.SeriesInstanceUID, "CT", [sources])
        drawn = sorted(slices[uid] for uid in sources)  # the slices the segmentation covers: the image is cut to them
        assert drawn == list(range(drawn[0], drawn[-1] + 1)), patient
        image = image[:, :, drawn[0]:drawn[-1] + 1]
        slices = {uid: k - drawn[0] for uid, k in slices.items() if drawn[0] <= k <= drawn[-1]}
        label = labels(segmentation, image, slices)
        (out / patient).mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(out / patient / "image.nii.gz"), True)
        sitk.WriteImage(label, str(out / patient / "labels.nii.gz"), True)
        millilitre = float(np.prod(image.GetSpacing())) / 1000
        counts = np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=4)[1:]
        print(patient, collection, date, phase, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(),
              "ml kidney, mass, cyst:", np.round(counts * millilitre, 1).tolist(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
