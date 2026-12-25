"""Build an isolated TP8 plugin. Pack each expert as [N/W,K/64,W,32 bytes]."""
from pathlib import Path
from shutil import copyfile
old=Path('tpbuild')
dst=Path('p0build')
dst.mkdir(exist_ok=True)
copyfile(old/'a3_stream_build.sh',dst/'a3_stream_build.sh')
src=(old/'a3_stream.asc').read_text()
i=src.index('        for (int i=0; i<2; ++i)')
j=src.rindex('    template<uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>')
src=src[:i]+Path('p0body.h').read_text()+src[j:]
src=src.replace('lx_stream_gemm','lx_p0_gemm')
src=src[:src.index('    if (k==5120 && n==640)')]
opts={5120:[(320,1024,128),(320,512,128),(320,640,128),(320,256,128),(320,1024,256),(640,512,128),(128,2560,512),(128,1280,256),(64,5120,1024),(320,512,256)],
      320:[(512,320,64),(640,320,64),(1024,320,64),(256,320,64),(320,320,64)]}
for k,tiles in opts.items():
    n=640 if k==5120 else 5120
    src+=f'    if (k=={k} && n=={n}) {{\n'
    for i,(w,sl,vk) in enumerate(tiles):
        assert (vk//64)*(w//16)<=255
        src+=f'        if(width=={i}) {{ STREAM_LAUNCH({k},{n},{w},{sl},{vk}); }}\n'
    src+='    }\n'
(dst/'a3_stream.asc').write_text(src+'}\n')
s=(old/'a3_stream_binding.cpp').read_text().replace('lx_stream_gemm','lx_p0_gemm').replace('lx_a3_stream','lx_p0_stream')
s=s[:s.index('    TORCH_CHECK((k == 5120')]+f"""    TORCH_CHECK(tile>=0 && ((k==5120 && n==640 && tile<{len(opts[5120])}) ||
                (k==320 && n==5120 && tile<{len(opts[320])})), "invalid packed tile");
"""+s[s.index('    check(q, q.device()'):]
s=s.replace('n/8}, false);','n/8}, true);')
(dst/'a3_stream_binding.cpp').write_text(s)
