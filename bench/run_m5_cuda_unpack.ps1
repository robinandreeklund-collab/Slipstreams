param([ValidateSet('unpack','experts','moments','sweep','mixed','gemv','direct','panel','answers','ablate','gain','gainpanel','extend','groupgain','groupgainpanel','tritgain','tritgainpanel','groupanswers','layeranswers','jointgain','jointgainpanel','calwide','widegain','widegainpanel','fastresident','layerpack','layerpanel','rotate','layerprotect','protectedpanel','momentpack','momentpanel','offload','cal65','pack65','protect65','pairpanel','layergain','rankone','rankridge','gainridge','gainridgepanel','rankonepanel','rankridgepanel','expand','overlap','replaytime','oracle','layerextend','refine','refinepanel','momentprotect','rerankpanel','coldpack','coldpanel','container','budgetpair','budgetfiles','calplus','jointrank','routecv','projectcv','projectexact','jointpair','distinctpair','projectpair','linked','lru','split','split65','splitrepeat','allroutes','globalcache','decoderoutes','decodecache','batchcache','answertrace','answercache','placetime','seedcache','traffic','fastplace','abtraffic','localcache','localtraffic','evaltrace','evaltraffic','matchedtraffic','wideplace','widetraffic','smalltraffic','entropy','ratecurve','ratepanel','ratehot','rateimpact','ratetier','ratefloor','ratemid','ratechannel','channelbits','mtptrace','mtpcache','mtptraffic','mtpcredit','mtpbigtraffic','mtpsmalltraffic','fixedpair','fixedreplay','fixedtime','fixed16','budgetreplay','reuse','fit16','fitreplay','adaptive16','forkprofile','future','warmcli','tailcredit','fetchgrid','exactwidth','exactaudit','layercredit','linearcli','secondcli','functional','linearaudit','widecli','autocli','onepass','chunkcli','keepcli','maxchunk','docs','dockeep','doctail','doccombo','eoscombo','exacttail','fixdoc','policy','policy16','forkdoc','latepub','gridoc','binsdoc','load4','layercost','costdoc','costbins','w2skip','w2stage','w2project','w2cold','w2exact','w2tile','w2wide','w2cache','w2merge','w2scatter','w2half','w2duo','w2duowide','w2sum','w2sumwide','w2pair27','w2pair27wide','w2word27','w2word27wide','w2vec27','w2vec27wide','w2cli','w2map','w2target','w2clock','w2gate','prefside','prefcheck','prefaudit','prefcompact','prefrepeat','prefcold','prefsmall','halves','halvescompact','ioorder','halfaudit','halfdocs','halfdocscompact','ioread','combined','comboct','comboctcompact','ioreadcompact','comboeos','comboeoscompact','splitread','splitreadcompact','fileread','readct','readctcompact','readeos','readeoscompact','readbytes','readbytescompact','balanced16','balancecheck','cacheeos','cachect','promptkeep','keepcompact','keepfull','keepstockcompact','keepstockfull','keepeosfull','keepeoscompact','keeplongfull','keeplongcompact','sparseprobe','sparsect','sparsewide','sparsegrid','sparsewide16','sparsegrid16','sparselong16','sparsefork16','sparsecache','sparseknee','sparserebatch','sparsemid16','sparsecli16','sparseclitime16','sparsedecode16','sparsedecodefull','verifierticks','sparsefit16','verifierfit','sparsefetch16','sparsefetchfull','sparsemtp16','fetchrepeat16','hitpilot16','hitpilotfull','fetchrepeatfull','verifiergrid','verifiergridfull','splitgridfull','fixedcalfull','fixedwarmfull','warmedge','calbytes','payloadfull','groupbytes','wideprefix','widetime','singletime','prefixcli','prefixe2e','stacke2e','stack16','stackbytes','prefixe2e16','widescratch','singleprefix','groupbytes16','payload16','payloadsmall','sparsefetchsmall','sparsepair','smoothcredit','rowfetch','rowearly','rowearlyrev','rowearlytrace','rowlisttrace','rowoverlap','rowjoined','compactreuse','jointreuse','histdecay','draftlog','draftcost','gate50','gatecost','gatepayload','prefixpressure','offline','srvprefix','srvlong','wideamix','wideselect','widebytes','widepressure','widegrid','widesplit','wide76','wideguard16','splitgrid27','widecombo27','widecapacity27','widerotate27','wide82rotate','widearena27','wideeos27','wideend27','shortchat27','shortwide27','shortpass27','shortseed27','shortcross27','shorttail27','shortfull27','shortrounds27','shortgate27','shortgate16','widegate16','widerepeat16','widethirty16','widefull27','widebins16','wideend16','widemulti16','widemultifull','widepair16','shortghost16','shortstamp27','shortgrid27','shortload27','shortmap27','shortbyte27','shortbyterepeat','shortfour27','shortfourrepeat','widefour27','widefourrepeat','wideeight27','wideeightrepeat','gateeight27','gateeightrepeat','gateeight16','gateeight16repeat','fulleight27','fulleightrepeat','multieight16','multieightrepeat','widerotate16','widecombo16','widehit27','scratch27','stackhit','maintick','attick','idxtick','gdptick','ikjoin','gdpair','iqjoin','amixfull','mixgroup','mixdirect','groupcli','groupcli16','mixaudit','robustkeep','pregain','preblock','robustpanel','gatejoin','gatehitfull','gatehit16','smoothfull','headtwofull','sidefourfull','smoothstock','sparsespread')][string]$Mode='unpack',[string[]]$Cases=@())
$ErrorActionPreference='Stop'
$bash='C:/Program Files/Git/bin/bash.exe'
$lock='../slipstream-handoff/engine/tools/gpu-lock.sh'
$id="stream-$Mode-$PID"
if(Test-Path "bench/m5_stream_cuda_$Mode.json"){throw 'duplicate'}
if((Test-Path ../slipstream-handoff/engine/tools/gpu.lock) -or (Test-Path .stream-lab/pause.flag)){throw 'reserved'}
if(Get-Process nvcc,cl,serve-q4,serve-m5,serve -ErrorAction SilentlyContinue){throw 'busy'}
$minutes=[Math]::Max(1,$Cases.Count)
if($Mode -in 'answers','groupanswers','layeranswers'){$minutes*=10}
if($Mode -in 'fixedtime','fixed16','fit16','adaptive16'){$minutes=40}
if($Mode -in 'warmcli','forkprofile','fetchgrid','exactwidth','linearcli','secondcli','functional','widecli','autocli','onepass'){$minutes=20}
if($Mode -in 'chunkcli','keepcli','maxchunk','docs','dockeep','doctail','doccombo','eoscombo','exacttail','fixdoc','policy','policy16','forkdoc','latepub','gridoc','binsdoc','load4','costdoc','costbins','w2cli','w2map','w2target','w2clock','w2gate','prefside','prefcheck','prefaudit','prefcompact','prefrepeat','prefcold','prefsmall','halves','halvescompact','ioorder','halfaudit','halfdocs','halfdocscompact','ioread','combined','comboct','comboctcompact','ioreadcompact','comboeos','comboeoscompact','splitread','splitreadcompact','fileread','readct','readctcompact','readeos','readeoscompact','readbytes','readbytescompact','balanced16','balancecheck','cacheeos','cachect','promptkeep','keepcompact','keepfull','keepstockcompact','keepstockfull','keepeosfull','keepeoscompact','keeplongfull','keeplongcompact','sparseprobe','sparsect','sparsewide','sparsegrid','sparsewide16','sparsegrid16','sparselong16','sparsefork16','sparsecache','sparseknee','sparserebatch','sparsemid16','sparsecli16','sparseclitime16','sparsedecode16','sparsedecodefull','verifierticks','sparsefit16','verifierfit','sparsefetch16','sparsefetchfull','sparsemtp16','fetchrepeat16','hitpilot16','hitpilotfull','fetchrepeatfull','verifiergrid','verifiergridfull','splitgridfull','fixedcalfull','fixedwarmfull','warmedge','calbytes','payloadfull','groupbytes','wideprefix','widetime','singletime','prefixcli','prefixe2e','stacke2e','stack16','stackbytes','prefixe2e16','widescratch','singleprefix','groupbytes16','payload16','payloadsmall','sparsefetchsmall','sparsepair','smoothcredit','rowfetch','rowearly','rowearlyrev','rowearlytrace','rowlisttrace','rowoverlap','rowjoined','compactreuse','jointreuse','histdecay','draftlog','draftcost','gate50','gatecost','gatepayload','prefixpressure','offline','srvprefix','srvlong','wideamix','wideselect','widebytes','widepressure','widegrid','widesplit','wide76','wideguard16','splitgrid27','widecombo27','widecapacity27','widerotate27','wide82rotate','widearena27','wideeos27','wideend27','shortchat27','shortwide27','shortpass27','shortseed27','shortcross27','shorttail27','shortfull27','shortrounds27','shortgate27','shortgate16','widegate16','widerepeat16','widethirty16','widefull27','widebins16','wideend16','widemulti16','widemultifull','widepair16','shortghost16','shortstamp27','shortgrid27','shortload27','shortmap27','shortbyte27','shortbyterepeat','shortfour27','shortfourrepeat','widefour27','widefourrepeat','wideeight27','wideeightrepeat','gateeight27','gateeightrepeat','gateeight16','gateeight16repeat','fulleight27','fulleightrepeat','multieight16','multieightrepeat','widerotate16','widecombo16','widehit27','scratch27','stackhit','maintick','attick','idxtick','gdptick','ikjoin','gdpair','iqjoin','amixfull','mixgroup','mixdirect','groupcli','groupcli16','mixaudit','robustkeep','pregain','preblock','robustpanel','gatejoin','gatehitfull','gatehit16','smoothfull','headtwofull','sidefourfull','smoothstock','sparsespread'){$minutes=30}
if($Mode -in 'exactaudit','linearaudit'){$minutes=5}
if($Mode -eq 'fastplace'){$minutes=3}
if($Mode -in 'traffic','abtraffic','localtraffic','evaltraffic','matchedtraffic','widetraffic','smalltraffic','mtptraffic','mtpbigtraffic','mtpsmalltraffic'){$minutes=8}
if($Mode -in 'answertrace','evaltrace'){$minutes=65}
if($Mode -eq 'decoderoutes'){$minutes=40}
if($Mode -in 'mtptrace','fixedpair'){$minutes=30}
if($Mode -eq 'allroutes'){$minutes=16}
if($Mode -eq 'ablate'){$minutes=6}
if($Mode -in 'gain','groupgain','tritgain','jointgain','widegain'){$minutes=3}
if($Mode -in 'gainpanel','groupgainpanel','tritgainpanel','jointgainpanel','widegainpanel'){$minutes=39}
if($Mode -in 'rotate','offload','overlap','linked','lru','split','split65','splitrepeat','globalcache','decodecache','batchcache','answercache','placetime','seedcache','localcache','wideplace','entropy','ratecurve','channelbits','mtpcache','mtpcredit','fixedreplay','budgetreplay','reuse','fitreplay','future','tailcredit','layercredit'){$minutes=3}
if($Mode -in 'layerprotect','momentprotect'){$minutes=3}
if($Mode -in 'layerpanel','protectedpanel','momentpanel','refinepanel','rerankpanel','coldpanel','budgetpair','jointpair','distinctpair','projectpair','ratepanel','ratehot','rateimpact','ratetier','ratefloor','ratemid','ratechannel'){$minutes=39}
if($Mode -in 'layerpack','momentpack'){$minutes=5}
if($Mode -in 'calwide','cal65','pack65','protect65','layergain','rankone','rankridge','gainridge','gainridgepanel','rankonepanel','rankridgepanel','expand','replaytime','refine','coldpack','container','budgetfiles','calplus','jointrank','routecv','projectcv','projectexact','w2skip','w2stage','w2project','w2cold','w2exact','w2tile','w2wide','w2cache','w2merge','w2scatter','w2half','w2duo','w2duowide','w2sum','w2sumwide','w2pair27','w2pair27wide','w2word27','w2word27wide','w2vec27','w2vec27wide'){$minutes=6}
if($Mode -in 'extend','layerextend'){$minutes=30}
& $bash $lock take $id "M5 CUDA $Mode correctness, up to $minutes min estimated"
if($LASTEXITCODE){throw 'GPU lock'}
try {
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='2'
    $env:CUDA_VISIBLE_DEVICES='0'
    $scriptName=$Mode
    $extra=@()
    if($Mode -eq 'widecli'){$scriptName='secondcli';$extra=@('wide')}
    if($Mode -eq 'linearcli'){$scriptName='exactwidth';$extra=@('linear')}
    if($Mode -eq 'budgetreplay'){$scriptName='fixedreplay';$extra=@('budgets')}
    if($Mode -eq 'fitreplay'){$scriptName='fixedreplay';$extra=@('fit16')}
    if($Mode -in 'fixed16','fit16','adaptive16'){$scriptName='fixedtime';$extra=@($Mode)}
    if($Mode -eq 'fastplace'){$scriptName='placetime';$extra=@('fast')}
    if($Mode -eq 'abtraffic'){$scriptName='traffic';$extra=@('ab')}
    if($Mode -eq 'localtraffic'){$scriptName='traffic';$extra=@('local')}
    if($Mode -eq 'evaltraffic'){$scriptName='traffic';$extra=@('eval')}
    if($Mode -eq 'matchedtraffic'){$scriptName='traffic';$extra=@('matched')}
    if($Mode -eq 'widetraffic'){$scriptName='traffic';$extra=@('wide')}
    if($Mode -eq 'smalltraffic'){$scriptName='traffic';$extra=@('small')}
    if($Mode -eq 'ratehot'){$scriptName='ratepanel';$extra=@('hot')}
    if($Mode -in 'ratefloor','ratemid'){$scriptName='ratetier';$extra=@($Mode)}
    if($Mode -in 'mtpbigtraffic','mtpsmalltraffic'){$scriptName='mtptraffic';$extra=@($Mode.Replace('traffic',''))}
    if($Mode -eq 'cal65'){$scriptName='calwide';$extra=@('65')}
    if($Mode -eq 'pack65'){$scriptName='layerpack';$extra=@('65')}
    if($Mode -eq 'splitrepeat'){$scriptName='split';$extra=@('repeat')}
    if($Mode -eq 'split65'){$scriptName='split';$extra=@('65')}
    if($Mode -eq 'lru'){$scriptName='overlap';$extra=@('lru')}
    if($Mode -eq 'linked'){$scriptName='overlap';$extra=@('linked')}
    if($Mode -eq 'budgetfiles'){$scriptName='container';$extra=@('budget')}
    if($Mode -eq 'rerankpanel'){$scriptName='refinepanel';$extra=@('rerank')}
    if($Mode -eq 'momentprotect'){$scriptName='layerprotect';$extra=@('moment')}
    if($Mode -eq 'protect65'){$scriptName='layerprotect';$extra=@('65')}
    if($Mode -eq 'momentpanel'){$scriptName='layerpanel';$extra=@('moment')}
    if($Mode -eq 'momentpack'){$scriptName='layerpack';$extra=@('moment')}
    if($Mode -eq 'protectedpanel'){$scriptName='layerpanel';$extra=@('protected')}
    if($Mode -eq 'fastresident'){$scriptName='resident'}
    if($Mode -eq 'widegainpanel'){$scriptName='gainpanel';$extra=@('wide')}
    if($Mode -eq 'widegain'){$scriptName='gain';$extra=@('wide')}
    if($Mode -eq 'jointgainpanel'){$scriptName='gainpanel';$extra=@('joint')}
    if($Mode -eq 'jointgain'){$scriptName='gain';$extra=@('joint')}
    if($Mode -eq 'tritgainpanel'){$scriptName='gainpanel';$extra=@('ternary')}
    if($Mode -eq 'tritgain'){$scriptName='gain';$extra=@('ternary')}
    if($Mode -eq 'groupgainpanel'){$scriptName='gainpanel';$extra=@('groups')}
    if($Mode -eq 'groupgain'){$scriptName='gain';$extra=@('groups')}
    if($Mode -in 'panel','answers','groupanswers','layeranswers','pairpanel','oracle'){
        if(!$Cases.Count -or ($Cases | Where-Object {$_ -notmatch '^[a-z_]+$'})){throw 'invalid panel'}
        $extra=$Cases
    }
    if($Mode -eq 'sweep'){$scriptName='moments';$extra=@('--mode','sweep')}
    & "$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe" -B -u "bench/check_m5_cuda_$scriptName.py" $id @extra
    if($LASTEXITCODE){throw "GPU verification stopped $LASTEXITCODE"}
} finally {
    & $bash $lock free $id
}
