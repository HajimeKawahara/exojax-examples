-- DR19 and DR20 allspec
SELECT TOP 50 ra,dec,instrument,sdss_id,apogee_id,mjd,sas_url
FROM allspec
WHERE ra BETWEEN 162.23
  AND 162.42
  AND dec BETWEEN -53.38
  AND -53.25;

-- DR17 apogeeStar
SELECT TOP 2500 apogee_id, [file],telescope,[field],ra,dec,snr,nvisits,starflag,vhelio_avg,verr,rv_teff,rv_ccfwhm,gaiaedr3_parallax AS plx,gaiaedr3_parallax_error AS eplx,gaiaedr3_phot_g_mean_mag AS g,gaiaedr3_phot_rp_mean_mag AS rp
FROM apogeeStar
WHERE gaiaedr3_parallax>12
  AND gaiaedr3_parallax>8*gaiaedr3_parallax_error
  AND gaiaedr3_phot_g_mean_mag+5*LOG10(ABS(gaiaedr3_parallax)+0.00001)>24.5
  AND snr>12
ORDER BY snr DESC;

-- DR17 apogeeVisit
SELECT apogee_id, [file],[field],plate,mjd,fiberid,telescope,snr,starflag,dateobs,jd,bc,vhelio,vrelerr
FROM apogeeVisit
WHERE apogee_id IN ('2M05053461+4648017',
'2M19544358+1801581',
'2M15010818+2250020',
'2M14230252+5146303',
'2M00251602+5422547',
'2M05392474+4038437',
'2M15210103+5053230',
'2M08072607+3213101',
'2M13202007+7213140',
'2M21272531+5553150',
'2M07564895+6649595',
'2M00452143+1634446',
'2M15242475+2925318',
'2M07140394+3702459',
'2M10031918-0105079',
'2M10541102-8505023',
'2M21381698+5257188',
'2M06521977-2534505',
'2M09474477+0224327',
'2M06154934-0100415',
'2M08440350+0434356',
'2M12493960+5255340',
'2M08490052+0220155',
'2M12201166+3315379',
'2M22153826-0809122',
'2M23062928-0502285',
'2M10225090+0032169',
'2M08080189+3157054',
'2M10543366+0503467',
'2M14432796+0316543')
ORDER BY apogee_id,snr DESC;
