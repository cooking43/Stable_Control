from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import patches as pa
from matplotlib.font_manager import FontProperties, fontManager
root=Path(__file__).resolve().parents[1]
save=root/'figs'
navy='#103657';blue='#087ECB';teal='#008574';purple='#495ACB';green='#568A0D';orange='#E45113'
sky='#EAF6FB';mint='#EAF7F3';lilac='#F1F3FB';lime='#F2F7DF';peach='#FFF2E6'
slate='#667E98';violet='#9174B0';red='#BD4629';line='#B7CBDB'
path=Path('C:/Windows/Fonts/msyh.ttc')
if path.exists():fontManager.addfont(str(path))
fonts={font.name for font in fontManager.ttflist}
families=[name for name in ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','PingFang SC','SimHei','WenQuanYi Zen Hei','DejaVu Sans') if name in fonts]
plt.rcParams.update({'font.family':families,'font.size':9,'mathtext.fontset':'stix','pdf.fonttype':42,
'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':line,'axes.titleweight':'bold','xtick.color':navy,'ytick.color':navy,
'xtick.major.size':2,'ytick.major.size':2,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':10,'axes.linewidth':.65,'axes.titlepad':9})
def finish(fig,key):
    for fmt,dpi in [('pdf',300),('png',145)]:
        fig.savefig(save/f'{key}.{fmt}',bbox_inches='tight',pad_inches=.055,dpi=dpi,facecolor='white')
    plt.close(fig)
def canvas(h):
    fig,ax=plt.subplots(figsize=(8.25,h*8.25/100))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,100),ylim=(0,h));ax.axis('off')
    return fig,ax
def txt(ax,x,y,s,c=navy,fs=9,w=False,ha='center'):
    ax.text(x,y,s,color=c,ha=ha,va='center',fontsize=fs,fontweight='bold' if w else 'normal')
def card(ax,x,y,w,h,bg,ec='none',radius=.85):
    ax.add_patch(pa.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size='+str(radius),edgecolor=ec,facecolor=bg,linewidth=.65))
def arrow(ax,x,y,X,Y,c=navy,ls='-'):
    ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=.82,linestyle=ls,color=c,shrinkA=0,shrinkB=0,mutation_scale=8))
def pathline(ax,xy,c=navy,ls='-'):
    ax.plot(*zip(*xy[:-1]),c=c,lw=.8,ls=ls);arrow(ax,*xy[-2],*xy[-1],c,ls)
def method():
    fig,ax=canvas(55)
    card(ax,.4,30.8,99,23.5,sky);card(ax,.4,5.5,99,21.5,mint)
    txt(ax,2,51.9,'(a)  离线校准',navy,10,True,'left')
    txt(ax,97,51.9,'按实际到达时刻传播扰动，训练数据只用于本阶段',blue,8.6,False,'right')
    txt(ax,2,24.7,'(b)  在线控制',navy,10,True,'left')
    txt(ax,97,24.7,'固定系数 · 当前及过去量测 · 每 50 ms 更新',teal,8.6,False,'right')
    def node(x,y,w,h,color,title,middle,bottom,fill='white'):
        card(ax,x,y,w,h,fill,color)
        txt(ax,x+w/2,y+h-2.55,title,color,9.2,True)
        txt(ax,x+w/2,y+h/2,middle,navy,10.5)
        txt(ax,x+w/2,y+2.35,bottom,navy,8.2)
    for args in [(2,34,19,14.8,blue,'公开运动回放',r'$z,\ \phi,\ \theta$','固定目标与缸约束'),
                 (24,34,21,14.8,orange,'队列与活动约束',r'$D c_k,\ D x_{k+1}$','逐拍求解 KKT 系统',peach),
                 (48,34,22,14.8,blue,'世界系误差传播',r'$D e_k,\ \Delta^2 (D e_k)$','同一物理时间轴'),
                 (73,34,24,14.8,purple,'精度预算下的校准',r'$\min\,\mathcal{A}\quad\mathcal{J}\leq B$','求解对偶变量与系数',lilac),
                 (2,9,19,12.5,blue,'测量与历史',r'$m_{k-48:k},\ x_k^m$','三通道与六杆'),
                 (24,9,21,12.5,teal,'到达时刻修正',r'$\delta r_{k+h|k}$','仅修正第 2 至 5 步'),
                 (48,9,22,12.5,orange,'约束分配',r'$G_{hji},\ Q_{k+h|k}$','首步命令与收缩盒',peach),
                 (73,9,24,12.5,teal,'六杆与刚性廊桥',r'$x_{k+1},\ p_{k+1}$','非线性正解与反馈')]:
        node(*args)
    for y,c in [(41.4,blue),(15.25,teal)]:
        for x,X in [(21,24),(45,48),(70,73)]:arrow(ax,x,y,X,y,c)
    pathline(ax,[(85,34),(85,28.9),(34.5,28.9),(34.5,21.5)],purple,'--')
    txt(ax,60,30.6,r'冻结 $\Theta$ 与预报系数',purple,8.4)
    pathline(ax,[(85,9),(85,3),(11.5,3),(11.5,9)],navy)
    txt(ax,48,1.4,'反馈杆位，更新已发指令队列',navy,8.4)
    finish(fig,'method')
def timing():
    fig,ax=canvas(37)
    txt(ax,21.5,35,'(a)  固定入口前的稳位任务',navy,10,True)
    txt(ax,74,35,'(b)  不同杆的命令首次生效时刻',navy,10,True)
    for k in range(3):
        xx=np.linspace(1,44,200);ax.plot(xx,4.8-1.7*k+.7*np.sin(xx/3+k),color=['#6BB1D6','#A1D4E8','#C4E2EE'][k],lw=1)
    ax.add_patch(pa.Polygon([(2,10),(27,7),(23,3.9),(5,6)],facecolor=sky,edgecolor=blue,lw=1.2))
    ax.plot([5,22],[10.7,8.6],color=slate,lw=3,solid_capstyle='round')
    for j,(x,x1) in enumerate([(6,10),(8,16),(12,9),(14,18),(18,14),(21,17)]):
        yy=10.7-.122*(x-5)
        ax.plot([x,x1],[yy,19],lw=1.8,color=teal if j%2 else blue,zorder=2)
        ax.scatter([x,x1],[yy,19],c=navy,s=9,zorder=3)
    ax.plot([8,19],[19,19],color=navy,lw=3)
    ax.plot([13.5,36.5],[20.3,20.3],color=teal,lw=2)
    ax.plot([13.5,36.5],[21.8,21.8],color=teal,lw=.75)
    for x in np.arange(13.5,36.6,4.6):ax.plot([x,x],[20.3,21.8],c=teal,lw=.7)
    ax.add_patch(pa.Polygon([(39,.8),(43,.8),(42,31.5),(40,31.5)],facecolor='#E1EAF3',edgecolor=slate,lw=.8))
    ax.plot([37.6,42],[20.3,20.3],color=orange,lw=2)
    ax.scatter([36.5],[20.3],color=teal,s=25,zorder=4)
    ax.scatter([37.6],[20.3],color=orange,s=25,zorder=4)
    arrow(ax,32,27,37.45,21.6,orange)
    txt(ax,30,29,'固定目标',orange,8.5,True)
    txt(ax,23,24.1,'刚性廊桥  6 m',teal,8.2)
    txt(ax,10,25,'上平台',navy,8.3)
    arrow(ax,9.2,23.4,11.9,20.25)
    txt(ax,27,14.4,'六杆机构',blue,8.2)
    arrow(ax,22.8,14.4,18.7,14.4,blue)
    txt(ax,29,8,'升沉 / 横摇 / 纵摇',navy,8.1)
    for h in range(6):txt(ax,58+7.3*h,30.9,r'$k$' if not h else '$k+'+str(h)+'$',navy,9.5)
    d=[1,3,2,4,2,3]
    for i in range(6):
        y=27-i*3.85
        txt(ax,51,y,'杆 '+str(i+1),navy,8.2)
        for h in range(6):
            c,t=(('#E9EEF4',slate) if h<=d[i] else ((teal,'white') if h==d[i]+1 else ('#BFE7DF',teal)))
            card(ax,54.5+h*7.3,y-1.66,7,3.3,c,'white',.3)
            txt(ax,58+h*7.3,y,('—' if h<=d[i] else ('$b_'+str(i+1)+'$' if h==d[i]+1 else '•')),t,9.2)
    for i,(c,t) in enumerate([('#E9EEF4','已固定'),(teal,'首次可调'),('#BFE7DF','后续可调')]):
        card(ax,51+i*16,1.7,2.9,2.05,c,'none',.3)
        txt(ax,55+i*16,2.7,t,navy,8.3,False,'left')
    finish(fig,'timing')
if __name__=='__main__':method();timing()
