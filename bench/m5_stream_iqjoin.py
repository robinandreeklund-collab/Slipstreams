"""Co-launch the two index matrices with QKV. IQ has its own normalized input."""
from pathlib import Path
import m5_stream_ikjoin as base
change=base.change
change("    float *ik_reference=nullptr;","    float *ik_reference=nullptr,*iq_scratch=nullptr;")
change("        if (ik_audit) ik_reference=card<float>(2*iD);","""        iq_scratch=card<float>(2*nD);
        if (ik_audit) ik_reference=card<float>(2*iH*iD);""")
a="          if (B.index==1 && snapping && P==2) maddb(m,B.ik,x,ikb,true,iD);"
change(a,a+"""
          if (sp && B.index==1 && snapping && P==2) {
              k_lnorm<<<P, BT, 0, sm>>>(x, B.iqn_w, B.iqn_b, qinr, nD, ieps, bf);
              // Keep original quantized x alive for QKV and IK until mrunb.
              std::swap(tq,iq_scratch);
              m.qin=nullptr;
              maddb(m,B.iq,qinr,iqbr,true,iH*iD);
              std::swap(tq,iq_scratch);
          }""")
a="""                k_lnorm<<<P, BT, 0, sm>>>(x, B.iqn_w, B.iqn_b, qinr, nD, ieps, bf);
                mulb(B.iq, qinr, iqbr, true, P);"""
change(a,"""                if (!snapping || P!=2) {
    """+a+"""
                } else if (ik_audit) {
                    k_lnorm<<<P, BT, 0, sm>>>(x, B.iqn_w, B.iqn_b, qinr, nD, ieps, bf);
                    mulb(B.iq,qinr,ik_reference,true,P);
                    audit_ik<<<grid(P*iH*iD),BT,0,sm>>>(iqbr,ik_reference,P*iH*iD);
                }""")
change('",iD,ik_host[0],ik_host[1]);','",iD*(1+iH),ik_host[0],ik_host[1]);')
Path(".stream-lab/m5_iqjoin.cu").write_text(base.src,encoding="utf-8")
