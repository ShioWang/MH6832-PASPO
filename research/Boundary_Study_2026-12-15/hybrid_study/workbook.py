"""Readable Excel tables generated directly from the analysis CSV files."""
from pathlib import Path
import xlsxwriter as X
import csv
root=Path(__file__).resolve().parent
def read(name):
    with (root/'results'/(name+'.csv')).open() as q:return list(csv.DictReader(q))
f=root/'PASPO 动静态融合实验数据.xlsx'
wb=X.Workbook(f,{'strings_to_urls':False})
wb.set_properties({'title':'PASPO 动静态融合实验数据','author':'MH6832 项目组'})
navy='#153A51';teal='#086964';cream='#FAF1DB';grey='#51697A'
def fmt(**kw):return wb.add_format(dict(font_name='Microsoft YaHei',font_size=10,valign='vcenter',**kw))
title=wb.add_format(dict(font_name='Microsoft YaHei',font_size=15,bold=True,valign='vcenter',font_color='white',bg_color=navy,indent=1))
caption=fmt(bg_color='#E9F3F4',font_color=navy,indent=1,text_wrap=True)
head=fmt(bg_color=teal,bold=True,font_color='white',text_wrap=True,align='center')
label=fmt(bg_color=navy,bold=True,font_color='white',align='center')
cells={}
for i,c in enumerate(['#FFFFFF','#F1F6F8',cream]):
    for k,code in dict(p='0.00%;[Red](0.00%);0.00%',n='0.00000;[Red](0.00000);0.00000',i='0',s='General',r='0.00E+00',v='0.0"×"',b='0" bp"',a='0"%"',d='+0.00;-0.00;0.00').items():
        cells[i,k]=fmt(num_format=code,bg_color=c,font_color=navy,align='center')
def setup(ws):
    ws.hide_gridlines(2);ws.set_zoom(92);ws.set_landscape();ws.fit_to_pages(1,0);ws.set_paper(9);ws.repeat_rows(0,2)
    ws.set_footer('&LMH6832  |  PASPO&R&P / &N')
def sheet(name,titletext,cap,file,cols,nfix=3):
    ws=wb.add_worksheet(name);setup(ws)
    n=len(cols);data=read(file)
    ws.merge_range(0,0,0,min(n-1,8),titletext,title);ws.set_row(0,34)
    ws.merge_range(1,0,1,min(n-1,8),cap,caption);ws.set_row(1,36)
    ws.set_row(2,35)
    for j,(key,lab,k) in enumerate(cols):
        ws.write(2,j,lab,head);ws.set_column(j,j,max(13,len(lab)*2.1+3))
    for i,r in enumerate(data):
        ws.set_row(3+i,19)
        hilite=r.get('primary')=='1' or (file in ('all_groups','per_seed') and r['dynamic_pct']=='50' and r['fee_bp']=='0' and r['vol']=='1.5')
        for j,(key,lab,k) in enumerate(cols):
            val=float(r[key])
            if k=='d':val*=100
            ws.write_number(i+3,j,val,cells[2 if hilite else i%2,k])
    ws.autofilter(2,0,2+len(data),n-1)
    ws.freeze_panes(3,nfix)
dims=[('vol','波动倍数','v'),('fee_bp','单边费率','b'),('dynamic_pct','动态占比','a')]
seed=[('seed','训练种子','i')]
cols=[('cum','累计收益','p'),('cvar05','尾部收益','p'),('mdd','最大回撤','p'),('turnover','单边换手','p'),('fees_over_initial','费用占初始资金','p'),('loss_share','亏损回合占比','p'),('reward','回合奖励','n'),('median','收益中位数','p'),('p05','收益 5% 分位','p'),('episodes','回合数','i'),('steps','决策数','i'),('violating_steps','违规步数','i'),('lp_failures','求解失败','i'),('proposal_violations','候选违规','i'),('max_linear_excess','最大线性超限','r'),('max_budget_error','最大权重和偏差','r'),('min_weight','最低权重','n')]
s=wb.add_worksheet('说明');setup(s);s.set_column('A:A',19);s.set_column('B:H',15)
s.merge_range('A1:H1','PASPO   /   动静态组合实验记录',title);s.set_row(0,36)
for j,(lab,note) in enumerate([
 ('目的','比较实时策略和固定配置的组合。0% 每期恢复到固定比例，100% 使用边界调整后的确定性 PASPO。'),
 ('主对照','浅黄色行标出高波动、零交易费、50% 动态占比。与 0% 和 100% 两端分别比较。其他比例和收费用于辅助分析。'),
 ('样本','两个训练种子、400 条配对市场路径、两档波动、两档交易费、五种比例。共 16,000 回合，不能当成 16,000 条独立行情。'),
 ('收益与风险','累计收益按 13 期复利计算。尾部收益为每个种子最差 20 条路径的平均收益。回撤列为各路径最大回撤的均值，按正数显示。'),
 ('换手与成本','单边换手按含现金的权重绝对变动和的一半计算，不计首次建仓。手续费包含建仓，按非现金买卖金额分别计收，无末期清仓。'),
 ('配对差值','差值表以百分点为单位。先按相同路径比较，再对两个种子等权平均。区间按路径重抽样，仅反映固定模型下的路径变动。胜率为差值大于零的路径比例。'),
 ('约束','容差 0.001。检查五条线性限制、权重和及权重范围。候选违规检查模型建议，0% 组未调用模型。执行违规检查实际交易。'),
 ('数据定位','完整结果 CSV 和动作矩阵另存于归档中。Excel 为静态数据快照，可筛选各组。路径编号从 0 开始，w0 为现金，w1 至 w12 为风险资产。'),
 ('复核','所有组合都根据自身持仓和净值逐期回放。独立核验结果与输入文件哈希随归档提供。')],2):
    s.write(j,0,lab,label);s.merge_range(j,1,j,7,note,caption);s.set_row(j,46)
sheet('全组结果','01    全部 20 组','同一模型内先对市场路径汇总，再对种子等权平均。每行 800 回合、10,400 次决策。','all_groups',dims+cols)
sheet('分种子','02    分训练种子结果','按市场和费率筛选以比较两个训练种子。每行 400 回合。','per_seed',dims+seed+cols)
sheet('配对差值','03    动态占比组减去参照组','黄色为预先指定的两项对照。除胜率外，绩效差值和区间均为百分点。尾部差值越正越好，换手差值越负代表交易越少。','paired_comparisons',dims+[('reference_pct','参照占比','a'),('cum_delta','收益差','d'),('lo95','95% 下界','d'),('hi95','95% 上界','d'),('seed1','种子 1 差值','d'),('seed2','种子 2 差值','d'),('win_share','胜率','p'),('tail_delta','尾部差','d'),('tail_lo','尾部下界','d'),('tail_hi','尾部上界','d'),('turn_delta','换手差','d'),('mdd_delta','回撤差','d')],4)
sheet('费用影响','04    10 bp 减零费用','每项都重新决策，差值包含手续费及其对后续动作的影响。单位为百分点。','cost_sensitivity',[dims[0],dims[2],('cost_scenario_minus_free','累计收益差','d'),('lo','区间下界','d'),('hi','区间上界','d')],2)
sheet('固定仓位','05    冻结的固定目标','各训练种子的固定权重来自另一批正常行情。现金列为 w0。','fixed_weights',seed+[(f'w{i}',f'w{i}','p')for i in range(13)],1)
sheet('逐路径','06    16,000 个回合','不同情景的相同路径号共享市场状态和冲击。可按种子、比例、行情、费率和路径号筛选。','per_episode',dims+seed+[('path','路径号','i')]+[cols[i] for i in [0,2,3,4,6]]+[('violation_steps','违规步数','i'),('max_linear_excess','线性超限','r')],5)
wb.close()
print(f.name,f.stat().st_size)
