// Fiji (ImageJ) Macro to let the user choose a TIFF file and analyze it iteratively
while(getBoolean("Continue Analysis?")){
	filePath = File.openDialog("Select a TIFF file");
	obtain_regions_intensities(filePath);
  }

print("Analysis Done!");


function obtain_regions_intensities(filepath){ 
	open(filepath);
	waitForUser("Inspect the image");
	if (getBoolean("Analyse this?")){
		// obtain all parameters from user for later use
		saveFolder = getDirectory("Select a folder to save profiles");
		sampleName = getString("Write the sample name", "sample");
		stageName = getString("Write stage name", "stage");
		
		channelsInput = getString("Enter channel numbers to analyse (comma-separated)", "1,2,3,4");
		channelsNum = split(channelsInput, ",");
		channelsNameInput = getString("Enter names for each channel (comma-separated, in the same order):", "Dapi,Doc,Pnr,Tin");
		channelNames = split(channelsNameInput, ",");
		
		roiInput = getString("Enter names for each roi (comma-separated):", "heart,roi1,roi2,bg");
		roiNames = split(roiInput, ",");
		
		// take at least 3 regions
		for (r=0; r<lengthOf(roiNames); r++){
			waitForUser("Draw Region of Interest and press OK");
			roiManager("add");
			roiname = roiNames[r];
			
			// now loop through each channel for the image
			numChannels = nSlices;
			getPixelSize(unit, pw, ph);
			// for each iteration, plot intensity profiles for the region for current channel
			// then save the profile at savePath
			for (c=0; c<lengthOf(channelsNum); c++){
				channelname = channelNames[c];
				Stack.setChannel(parseInt(channelsNum[c]));
				print("Channel "+channelname);
				
				// plot profile of the drawn region
				profile = getProfile();
				csvName = sampleName+"_"+stageName+"_"+channelname+"_"+roiname;
				savePath = saveFolder + "/" + csvName + ".csv";
				
				// save profile
				for (i=0; i<profile.length; i++){
					distance = i * pw;
				    setResult("Distance_(microns)", i, distance);
				    setResult("Gray_Value", i, profile[i]);
				    updateResults();
				}
				saveAs("Results", savePath);
				print("Profile saved to:" + savePath);
				
			}
		}
		waitForUser("Take Pictures or Other Checks");
		}
	close("*");
}
