%% Parameter augmentation. Results are computed by summarize.py and alternative.py.
here = fileparts(mfilename('fullpath'));
out=fullfile(here,'verified');
A=readtable(fullfile(out,'combined_summary.csv'),'TextType','string');
M=readtable(fullfile(out,'fold0.csv'),'TextType','string');
S=readtable(fullfile(out,'measured.csv'),'TextType','string');
col=[.15 .19 .24;.04 .41 .65;.84 .28 .12;.04 .53 .39;.49 .34 .63];
names=["Cubic","Direct DRSN","Residual DRSN","Aug. direct DRSN","Aug. residual DRSN"];
codes=["cubic","direct_nom","residual_nom","direct_aug","residual_aug"];
c=["nominal","shift","dilation","noise_jitter","spot3","spot10","late2","noise20"];
labs=["Original","Carrier shift","Time scaling","Scaling + noise + jitter","3 μm spot","10 μm spot","2 ns later","20 dB noise"];
err=zeros(8,5); mx=err;
for i=1:8
    for j=1:5
        m=A.method==codes(j)& A.condition==c(i);
        err(i,j)=A.MAE_um(m);mx(i,j)=A.max_abs_um(m);
    end
end
figure('Name','Fig4_8','NumberTitle','off','Color','w','Position',[50,80,1140,530]);
t=tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for z=1:2
    ax=nexttile;hold on;
    for j=1:5
        tab=err;
        if z==2,tab=mx;end
        sym={'o','s','^','d','v'};
        plot(tab(:,j), (1:8)+(j-3)*.123,sym{j},'Color',col(j,:),'MarkerSize',6.8,'LineWidth',1.3,...
            'MarkerFaceColor',col(j,:));
    end
    set(ax,'YDir','reverse','XScale','log','YTick',1:8,'YTickLabel',labs,'FontName','Times New Roman','FontSize',12.8);
    if z==2,ax.YTickLabel=[];end
    ylim([.45,8.55]); xlim([.00025 2.5]); xticks([.001 .01 .1 1]);
    ax.XGrid='on';ax.YGrid='off';
    for r=1:7
        yline(r+.5,'-','Color',[.87,.89,.91],'LineWidth',.75,'HandleVisibility','off');
    end
    box on
    if z==1
        xlabel('Mean absolute error (μm)');title('(a) Mean error','FontWeight','normal');
        lg=legend(names,'Box','off','Orientation','horizontal','FontSize',11.7,'NumColumns',3);
        lg.Layout.Tile='south';
    else
        xlabel('Maximum absolute error (μm)');title('(b) Worst individual error','FontWeight','normal');
    end
end
savePlot(out,'Fig4_8')
M=sortrows(M(M.scan=="20261109/take03",:),'site_id');
assert(height(M)==200);
d1=mean(M{:,{'direct_nom_42','direct_nom_2026','direct_nom_3407'}},2);
d2=mean(M{:,{'direct_aug_42','direct_aug_2026','direct_aug_3407'}},2);
r=mean(M{:,{'residual_aug_42','residual_aug_2026','residual_aug_3407'}},2);
s=std(M{:,{'residual_aug_42','residual_aug_2026','residual_aug_3407'}},0,2);
figure('Name','Fig5_9','NumberTitle','off','Color','w','Position',[50,80,1100,470]);
t=tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
x=M.x_nominal_mm;
ax=nexttile;hold on
plot(x,d1,'-','Color',col(2,:),'LineWidth',1.15)
plot(x,d2,'-','Color',col(4,:),'LineWidth',1.15)
yline(6,':','Color',col(1,:),'LineWidth',1.5);
ylabel('Predicted thickness (μm)');xlabel('Nominal position (mm)');
set(ax,'FontSize',13,'FontName','Times New Roman');box on
title('(a) Direct regression','FontWeight','normal');
ylim([min([d1;d2])-.08,max([d1;d2])+.38]);
legend({'Original training','Augmented training','Lower bound'},'Location','north','Box','off','NumColumns',2,'FontSize',11.2);
ax=nexttile;hold on
plot(x,r-M.cubic,'-','Color',col(5,:),'LineWidth',1.15)
plot(x,s,'-','Color',col(3,:),'LineWidth',1.1)
yline(0,':','Color',col(1,:),'LineWidth',1.3,'HandleVisibility','off')
ylabel('Thickness difference (μm)');xlabel('Nominal position (mm)');
set(ax,'FontSize',13,'FontName','Times New Roman');box on
title('(b) Augmented residual regression','FontWeight','normal')
ylim([min(r-M.cubic)-.035,max([s;r-M.cubic])+.13]);
legend({'Correction to cubic','SD across seeds'},'Location','north','Box','off','FontSize',11.2);
savePlot(out,'Fig5_9')
function savePlot(out,name)
    movegui(gcf,'center');drawnow;
    savefig(gcf,fullfile(out,[name,'.fig']));
    exportgraphics(gcf,fullfile(out,[name,'.png']),'Resolution',330);
    close(gcf);
end
