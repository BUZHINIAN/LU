%% Figures for the three residual encoders in Fig. 4.6
here=fileparts(mfilename('fullpath'));
dest=fullfile(here,'figure46');
A=readtable(fullfile(dest,'by_thickness.csv'),'TextType','string');
S=readtable(fullfile(dest,'scan_summary.csv'),'TextType','string');
D=readtable(fullfile(dest,'site_estimates.csv'),'TextType','string');
codes=["cubic","tsla_attachment_aug","os_attachment_aug","wavelet_attachment_aug"];
names=["Cubic","ASB + ICB","OS-block","Adaptive wavelet"];
colors=[.13 .16 .21;.10 .38 .68;.81 .27 .13;.02 .52 .38];
markers={'o','s','^','d'};
figure('Name','Fig4_9','Color','w','Visible','on','Position',[50 70 1150 490]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
cc=["shift","dilation"];tt=["(a) Carrier shift","(b) Time scaling"];
for k=1:2
    ax=nexttile;hold on
    for m=1:4
        sub=sortrows(A(A.condition==cc(k) & A.model==codes(m),:),'h_um');
        assert(height(sub)==20);
        plot(sub.h_um,sub.MAE_um,'Color',colors(m,:),'Marker',markers{m},'MarkerFaceColor','w','MarkerSize',5.8,'LineWidth',1.3)
    end
    set(ax,'YScale','log','YGrid','on','FontName','Times New Roman','FontSize',14)
    title(tt(k),'FontWeight','normal');xlabel('Film thickness (μm)');ylabel('Mean absolute error (μm)')
    if k==2, set(ax,'YScale','linear');ylim([0 .095]);else,ylim([0.00055 .105]);end;xlim([5.96 8.04]);xticks(6:.5:8);box on
    if k==1
        lg=legend(names,'Orientation','horizontal','Box','off','FontSize',13);
        lg.Layout.Tile='south';
    end
end
savePanel(dest,'Fig4_9')
figure('Name','Fig5_10','Color','w','Visible','on','Position',[50 70 1120 490]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
ax=nexttile;hold on
for m=1:4
    sub=sortrows(S(S.model==codes(m),:),'scan');
    assert(height(sub)==4);
    errorbar((1:4)+(m-2.5)*.165,sub.median_um,sub.median_um-sub.Q1_um,sub.Q3_um-sub.median_um,...
     'Color',colors(m,:),'LineStyle','none','Marker',markers{m},'MarkerFaceColor','w','MarkerSize',7,'CapSize',8,'LineWidth',1.65)
end
set(ax,'YGrid','on','FontName','Times New Roman','FontSize',13);
xticks(1:4);xticklabels({'Nov 8 (2)','Nov 9 (3)','Nov 10 (1)','Nov 10 (4)'});
xlim([.55 4.45]);ylim([6.1 7.45]);box on
title('(a) Scan medians','FontWeight','normal');ylabel('Estimated thickness (μm)');xlabel('Scan date and run')
lg=legend(names,'Orientation','horizontal','Box','off','FontSize',13);lg.Layout.Tile='south';
ax=nexttile;hold on
sub=sortrows(D(D.scan=="20261109/take03",:),'site_id');assert(height(sub)==200)
for m=2:4
    a=sub.(char(codes(m)+"_seed_sd"));
    plot(sort(a),(1:200)/200,'Color',colors(m,:),'LineWidth',2.0)
end
set(ax,'YGrid','on','FontName','Times New Roman','FontSize',13);
xlabel('SD across three seeds (μm)');ylabel('Cumulative fraction of sites');
title('(b) Seed variability','FontWeight','normal');xlim([0 inf]);ylim([0 1.03]);box on
savePanel(dest,'Fig5_10')
function savePanel(dest,label)
    drawnow;movegui(gcf,'center');
    savefig(gcf,fullfile(dest,[label '.fig']));
    exportgraphics(gcf,fullfile(dest,[label '.png']),'Resolution',330);close(gcf)
end
