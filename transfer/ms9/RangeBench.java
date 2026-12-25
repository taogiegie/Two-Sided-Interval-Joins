package io.github.algorithms.msindex;
import java.nio.*;
import java.nio.file.*;
import java.io.*;
import java.util.*;
import java.util.logging.*;
import java.lang.management.ManagementFactory;
import org.jtransforms.fft.DoubleFFT_1D;
import io.github.utils.*;
import io.github.io.DataManager;
import io.github.algorithms.AlgorithmType;
import io.github.algorithms.mass.MassRange;
import pl.edu.icm.jlargearrays.ConcurrencyUtils;
import static io.github.utils.Parameters.*;

public class RangeBench {
 static double tau=.95;
 static int stride;
 static long checked=0, segs=0, points=0;
 static boolean mass=false;
 static boolean sweep=false;
 static MassRange energy;
 static double[][][] read(ByteBuffer f,int n) {
   double[][][] x=new double[n][2][];
   for(int i=0;i<n;i++){
     int m=f.getInt();
     for(int j=0;j<2;j++){
        x[i][j]=new double[m];
        f.asDoubleBuffer().get(x[i][j]);
        f.position(f.position()+m*8);
     }
   }
   return x;
 }
 // Training archive only. Mean relative fraction of squared distance over all unordered pairs.
 static void fit(int edge) throws IOException {
    final Random rnd=new Random(1);
    final int t=100, m=qLen;
    double[][] fft=new double[t][m*2];
    var dft = new DoubleFFT_1D(m);
    for(int i=0;i<t;i++){
        int j=rnd.nextInt(N),start=rnd.nextInt(DataManager.data[j][0].length-m+1);
        var z=lib.znorm(Arrays.copyOfRange(DataManager.data[j][0],start,start+m));
        System.arraycopy(z,0,fft[i],0,m);
        dft.realForwardFull(fft[i]);
    }
    double[] weights=new double[100];
    int pairs=0;
    for(int i=0;i<t;i++)for(int j=0;j<i;j++){
        double sq=0;
        for(int h=0;h<2*m;h++){double v=fft[i][h]-fft[j][h];sq+=v*v;}
        if(sq<1e-10)continue;
        pairs++;
        for(int h=1;h<weights.length && h<m/2;h++){
            double u=fft[i][h*2]-fft[j][h*2],v=fft[i][h*2+1]-fft[j][h*2+1];
            weights[h]+=2*(u*u+v*v)/sq;
        }
    }
    for(int h=0;h<weights.length;h++)weights[h]/=pairs;
    Path cfg=Path.of(fftConfigPath);
    Files.createDirectories(cfg);
    Files.writeString(cfg.resolve("diffs_norm.json"),"{\"eeg_e0\":"+Arrays.toString(weights)+"}");
 }
 static void direct(CandidateSegment c,double[] q,double threshold,ArrayList<Long> hits){
   int i=c.getTimeSeriesIndex();double[] x=DataManager.data[i][0];checked+=c.getLength();
   outer:for(int u=c.getStart();u<=c.getEnd();u++){
     double sd=DataManager.getStd(i,0,u);
     if(sd<=0)continue;
     double iv=1/sd,b=-DataManager.getMean(i,0,u)*iv;
     double sum=0;
     for(int j=0;j<qLen;j++){
        double y=x[u+j]*iv+b-q[j];
        sum+=y*y;
        if(sum>threshold)continue outer;
     }
     hits.add(((long)i<<32)|u);
   }
 }
 static ArrayList<Long> probe(MSIndex idx,double[] raw,int start) {
   double threshold=2*qLen*(1-tau+1e-7);
   double[][] q={lib.znorm(Arrays.copyOfRange(raw,start,start+qLen))};
   if(sweep){checked+=nSubsequences;points+=nSubsequences;segs+=N;return energy.probe(q,threshold);}
   var pq=DFTUtils.getQueryDFTs(q,idx.kMeans);
   var mbr=new MinimumBoundingRectangle(pq._1(),pq._1(),kMeansClusters==0?null:new LandmarkMBR(pq._2()));
   ArrayList<Long> hits=new ArrayList<>();
   var candidates=new ArrayList<CandidateSegment>();
   for(var e:idx.tree.search(mbr,new RunningThreshold(threshold))){
      CandidateSegment c=e.value();segs++;points+=c.getLength();
      if(mass)candidates.add(c);else direct(c,q[0],threshold,hits);
   }
   if(mass && candidates.size()>0){
     var norms=DFTUtils.getQNorms(q);var sq=DFTUtils.getSumsOfSquares(q);
     for(var group:CandidateSegment.groupByTimeSeriesIndex(candidates).values())
       for(CandidateSegment c: DFTUtils.optimizeCandidates(group,threshold)){
          double[][] dist=DFTUtils.MASS(c,norms,sq);
          checked+=c.getLength();
          for(int p=0;p<dist.length;p++)if(dist[p][0]<=threshold)
            hits.add(((long)c.getTimeSeriesIndex()<<32)|(p+c.getStart()));
       }
   }
   currQueryId++;
   return hits;
 }
 static void run(String tag,int edge,double[][][] x,double[][][] y,PrintWriter out,PrintWriter times,PrintWriter stats) throws Exception {
   long t=System.nanoTime();nSubsequences=0;maxM=0;
   fftConfigPath="config/"+tag+"_"+edge;
   indexing=false;
   setDependentParametersPreLoad();
   DataManager.data=new double[N][1][];
   for(int i=0;i<N;i++){
      DataManager.data[i][0]=lib.znorm(x[i][edge]);int n=x[i][edge].length;
      maxM=Math.max(n,maxM);nSubsequences+=n-qLen+1;
   }
   indexLeafSize=0;fftCoefficients=null;
   if(!sweep)fit(edge);
   setDependentParametersPostLoad(); DataManager.computeMeansStds();
   MSIndex idx=null;
   if(sweep){energy=new MassRange();energy.buildIndex();}
   else{idx=new MSIndex(true);idx.buildIndex();}
   double prep=(System.nanoTime()-t)*1e-9;
   System.err.printf("tag=%s edge=%d coefficients=%s leaf=%d build=%.3fs%n",tag,edge,Arrays.toString(fftCoefficients),indexLeafSize,prep);
   double measured=0;long lines=0, windows=0;
   checked=0;segs=0;points=0;
   for(int i=0;i<y.length;i++){
      double qsec=0;long ns=segs,nc=checked,nh=lines,np=points;
      for(int s=stride-1;s<=y[i][edge].length-qLen;s+=stride){
         t=System.nanoTime();
         var hits=probe(idx,y[i][edge],s);
         qsec+=(System.nanoTime()-t)*1e-9;
         for(long z:hits)out.println(i+","+s+","+(z>>>32)+","+(z&0xffffffffL));
         lines+=hits.size();windows++;
      }
      measured+=qsec;
      times.println(edge+","+i+","+qsec+","+(segs-ns)+","+(points-np)+","+(checked-nc)+","+(lines-nh));times.flush();
      if(i%10==0)System.err.printf("q=%d elapsed=%.3f hits=%d%n",i,measured,lines);
   }
   String coeff=Arrays.toString(fftCoefficients).replace(","," ");
   stats.println(edge+","+fftCoveredDistance+","+coeff+","+indexLeafSize+","+nSubsequences+","+prep+","+measured+","+(sweep?energy.memoryUsage():idx.memoryUsage())+","+windows+","+segs+","+points+","+checked+","+lines);
   stats.flush();out.flush();
 }
 public static void main(String[] args) throws Exception {
   Locale.setDefault(Locale.US);
   Logger.getGlobal().setLevel(Level.WARNING);
   String tag=args[0],dest=args[1];tau=Double.parseDouble(args[2]);
   mass=args[3].equals("mass");fftCoveredDistance=Double.parseDouble(args[4]);
   sweep=args[3].equals("sweep");
   algorithmType=sweep?AlgorithmType.MASS:AlgorithmType.MSINDEX;normalize=true;dataPath="eeg";seed=1;
   parallel=false;channels=nQueryChannels=1;variatePaths.add(Path.of("e0"));
   DataManager.selectedVariatesSet=new HashSet<>(List.of(0));
   ConcurrencyUtils.setNumberOfThreads(1);
   ByteBuffer f=ByteBuffer.wrap(Files.readAllBytes(Path.of(tag+".bin"))).order(ByteOrder.LITTLE_ENDIAN);
   N=f.getInt();int nq=f.getInt();qLen=f.getInt();stride=f.getInt();
   double[][][] x=read(f,N),y=read(f,nq);
   if(f.hasRemaining())throw new RuntimeException("trailing bytes");
   f=null;
   String root=dest;
   for(int rep=0;rep<=Integer.parseInt(args[5]);rep++){
   dest=root+"_r"+rep; currQueryId=0;
   try(PrintWriter out=new PrintWriter(dest+".csv");PrintWriter ts=new PrintWriter(dest+"_times.csv");PrintWriter st=new PrintWriter(dest+"_stats.csv")){
      out.println("q,t,f,u");
      ts.println("edge,q,seconds,segments,positions,verified,passing");
      st.println("edge,coverage,coeffs,leaf_size,source_positions,build_s,search_s,tree_estimate_mb,probes,segments,positions,verified,passing");
      for(int e=0;e<2;e++)run(dest,e,x,y,out,ts,st);
   }
   }
   System.exit(0);
 }
}
